# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable T5-to-CLIP exact word-parallel BPE transcoder.

Helios v0.7.4 runs a single frontend tokenizer (T5 SentencePiece via PROMPT_RAW_TEXT).
This module reconstructs exact CLIP-L BPE token IDs [B, 77] directly on device inside
the captured DIFFUSION_ENCODE CUDA graph with zero host synchronization:

1. Gather precomputed lowercased UTF-8 bytes for each valid raw T5 token ID.
2. Run a vectorized 1D stencil matching CLIP's pre-tokenizer regex
   (contractions 's/'t/'re/'ve/'m/'ll/'d, letters, single digits, punctuation;
   ASCII-exact for runs up to _MAX_WORD_LEN=28 bytes, with non-ASCII UTF-8
   bytes >= 128 approximated as letters).
3. Pack initial byte tokens into a [B, MAX_WORDS=75, MAX_WORD_LEN=28] grid
   (contiguous runs longer than 28 bytes are truncated at _MAX_WORD_LEN and omit
   the trailing </w> marker).
4. Execute MAX_WORD_LEN - 1 fixed sequential minimum-rank BPE merge steps across all
   words in parallel using a compact open-addressed linear-probing hash table of all
   48,894 CLIP merges (~2.3 MB total static device tables).
5. Compact the first 75 tokens and frame with BOS (49406) and EOS/PAD (49407).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

CLIP_BOS_ID = 49406
CLIP_EOS_ID = 49407
CLIP_MAX_LENGTH = 77
CLIP_BODY_LENGTH = CLIP_MAX_LENGTH - 2  # 75
_PAD_TOK = 49408
_INF_RANK = 1 << 30
_HASH_SIZE = 131072
_HASH_MASK = _HASH_SIZE - 1
_HASH_MUL = 2654435761
_MAX_BYTES = 2048
_MAX_WORDS = 75
_MAX_WORD_LEN = 28


def _bytes_to_unicode() -> dict[int, str]:
    """CLIP / GPT-2 reversible byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def _pack_pair_i32(a: int, b: int) -> int:
    u32 = ((a & 0xFFFF) << 16) | (b & 0xFFFF)
    return u32 - 0x100000000 if u32 >= 0x80000000 else u32


class T5ToClipBpeTranscoder(nn.Module):
    """Pure fixed-shape PyTorch tensor transcoder from raw T5 IDs to CLIP-L IDs."""

    def __init__(
        self,
        *,
        t5_bytes: torch.Tensor,
        t5_lens: torch.Tensor,
        byte_to_mid: torch.Tensor,
        byte_to_eow: torch.Tensor,
        ht_key: torch.Tensor,
        ht_rank: torch.Tensor,
        ht_merged: torch.Tensor,
        max_probe: int,
    ) -> None:
        super().__init__()
        self.vocab_size_t5 = int(t5_bytes.shape[0])
        self.max_piece_bytes = int(t5_bytes.shape[1])
        self.max_probe = int(max_probe)
        self.register_buffer("t5_bytes", t5_bytes.to(torch.uint8), persistent=True)
        self.register_buffer("t5_lens", t5_lens.to(torch.int32), persistent=True)
        self.register_buffer("byte_to_mid", byte_to_mid.to(torch.int32), persistent=True)
        self.register_buffer("byte_to_eow", byte_to_eow.to(torch.int32), persistent=True)
        self.register_buffer("ht_key", ht_key.to(torch.int32), persistent=True)
        self.register_buffer("ht_rank", ht_rank.to(torch.int32), persistent=True)
        self.register_buffer("ht_merged", ht_merged.to(torch.int32), persistent=True)
        self.register_buffer("probe_offsets", torch.arange(self.max_probe + 1, dtype=torch.int64), persistent=False)

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Path,
        *,
        device: torch.device | str | int = "cpu",
    ) -> T5ToClipBpeTranscoder:
        """Build static lookup and BPE hash tables directly from checkpoint tokenizer files."""
        clip_dir = snapshot / "tokenizer"
        t5_dir = snapshot / "tokenizer_2"

        clip_vocab: dict[str, int] = json.loads((clip_dir / "vocab.json").read_text(encoding="utf-8"))
        merges_lines = (clip_dir / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
        if not merges_lines:
            raise ValueError(f"CLIP merges.txt at {clip_dir} contains no merge rules")

        ht_key = torch.full((_HASH_SIZE,), -1, dtype=torch.int32)
        ht_rank = torch.full((_HASH_SIZE,), _INF_RANK, dtype=torch.int32)
        ht_merged = torch.full((_HASH_SIZE,), -1, dtype=torch.int32)

        max_probe = 0
        for rank, line in enumerate(merges_lines):
            parts = line.split()
            if len(parts) != 2:
                continue
            a_s, b_s = parts
            merged_s = a_s + b_s
            if a_s not in clip_vocab or b_s not in clip_vocab or merged_s not in clip_vocab:
                continue
            a, b, m = clip_vocab[a_s], clip_vocab[b_s], clip_vocab[merged_s]
            key_u64 = (a << 16) | b
            key_i32 = _pack_pair_i32(a, b)
            h = ((key_u64 * _HASH_MUL) >> 15) & _HASH_MASK
            probe = 0
            while int(ht_key[h].item()) != -1:
                h = (h + 1) & _HASH_MASK
                probe += 1
            ht_key[h] = key_i32
            ht_rank[h] = rank
            ht_merged[h] = m
            if probe > max_probe:
                max_probe = probe

        byte_enc = _bytes_to_unicode()
        byte_to_mid = torch.tensor([clip_vocab[byte_enc[b]] for b in range(256)], dtype=torch.int32)
        byte_to_eow = torch.tensor([clip_vocab[byte_enc[b] + "</w>"] for b in range(256)], dtype=torch.int32)

        t5_json = json.loads((t5_dir / "tokenizer.json").read_text(encoding="utf-8"))
        vocab_entries = t5_json["model"]["vocab"]
        special_ids: set[int] = {0, 1, 2}
        for tok in t5_json.get("added_tokens", ()):
            if tok.get("special", False):
                special_ids.add(int(tok["id"]))

        vocab_size_t5 = len(vocab_entries)
        encoded_pieces: list[bytes | None] = [None] * vocab_size_t5
        max_piece_bytes = 1
        for tid, entry in enumerate(vocab_entries):
            if tid in special_ids:
                continue
            bs = entry[0].replace("\u2581", " ").lower().encode("utf-8")
            if bs:
                encoded_pieces[tid] = bs
                if len(bs) > max_piece_bytes:
                    max_piece_bytes = len(bs)
        t5_bytes = torch.zeros((vocab_size_t5, max_piece_bytes), dtype=torch.uint8)
        t5_lens = torch.zeros((vocab_size_t5,), dtype=torch.int32)
        for tid, bs in enumerate(encoded_pieces):
            if bs is not None:
                length = len(bs)
                t5_bytes[tid, :length] = torch.tensor(list(bs), dtype=torch.uint8)
                t5_lens[tid] = length

        module = cls(
            t5_bytes=t5_bytes,
            t5_lens=t5_lens,
            byte_to_mid=byte_to_mid,
            byte_to_eow=byte_to_eow,
            ht_key=ht_key,
            ht_rank=ht_rank,
            ht_merged=ht_merged,
            max_probe=max_probe,
        )
        return module.to(device=device).eval()

    def _hash_lookup(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key_u64 = (a.to(torch.int64) << 16) | b.to(torch.int64)
        key_i32 = key_u64.to(torch.int32)
        h = ((key_u64 * _HASH_MUL) >> 15) & _HASH_MASK
        probes = self.probe_offsets.view(-1, *([1] * h.ndim))
        idx = (h.unsqueeze(0) + probes) & _HASH_MASK
        hits = self.ht_key[idx] == key_i32.unsqueeze(0)
        ranks = torch.where(hits, self.ht_rank[idx], torch.full_like(self.ht_rank[idx], _INF_RANK))
        min_rank, best_probe = ranks.min(dim=0)
        best_idx = idx.gather(0, best_probe.unsqueeze(0)).squeeze(0)
        merged = torch.where(
            min_rank < _INF_RANK,
            self.ht_merged[best_idx],
            torch.full_like(a, -1, dtype=torch.int32),
        )
        return min_rank, merged

    def _transcode_single(self, t5_ids: torch.Tensor, query_len: torch.Tensor) -> torch.Tensor:
        device = t5_ids.device
        seq_len = int(t5_ids.shape[0])
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        valid_t5 = pos < query_len.to(torch.int64)
        safe_ids = torch.where(
            valid_t5,
            t5_ids.to(torch.int64).clamp(0, self.vocab_size_t5 - 1),
            torch.zeros_like(t5_ids, dtype=torch.int64),
        )

        # 1. Decode T5 token IDs into a flat lowercased UTF-8 byte buffer [MAX_BYTES].
        bmat = self.t5_bytes[safe_ids]
        blen = torch.where(valid_t5, self.t5_lens[safe_ids], torch.zeros(seq_len, dtype=torch.int32, device=device))
        cpos = torch.arange(self.max_piece_bytes, device=device, dtype=torch.int32).unsqueeze(0)
        valid_byte = cpos < blen.unsqueeze(1)
        flat_valid = valid_byte.reshape(-1)
        flat_bytes = bmat.reshape(-1)
        dst = torch.cumsum(flat_valid.to(torch.int64), dim=0) - 1
        in_bounds = flat_valid & (dst < _MAX_BYTES)
        buf_ext = torch.full((_MAX_BYTES + 1,), 32, dtype=torch.uint8, device=device)
        buf_ext.scatter_(
            0,
            torch.where(in_bounds, dst, torch.full_like(dst, _MAX_BYTES)),
            torch.where(in_bounds, flat_bytes, torch.full_like(flat_bytes, 32)),
        )
        buf = buf_ext[:_MAX_BYTES]

        # 2. Vectorized CLIP pre-tokenizer regex byte classification.
        is_space = (buf == 32) | (buf == 9) | (buf == 10) | (buf == 13)
        is_letter = ((buf >= 97) & (buf <= 122)) | (buf >= 128)
        is_digit = (buf >= 48) & (buf <= 57)
        is_apos = buf == 39

        pad1 = torch.full((1,), 32, dtype=torch.uint8, device=device)
        pad2 = torch.full((2,), 32, dtype=torch.uint8, device=device)
        b_p1 = torch.cat((buf[1:], pad1))
        b_p2 = torch.cat((buf[2:], pad2))
        is_c1 = is_apos & (
            (b_p1 == ord("s")) | (b_p1 == ord("t")) | (b_p1 == ord("m")) | (b_p1 == ord("d"))
        )
        is_c2 = is_apos & (
            ((b_p1 == ord("r")) & (b_p2 == ord("e")))
            | ((b_p1 == ord("v")) & (b_p2 == ord("e")))
            | ((b_p1 == ord("l")) & (b_p2 == ord("l")))
        )
        z1 = torch.zeros(1, dtype=torch.bool, device=device)
        z2 = torch.zeros(2, dtype=torch.bool, device=device)
        c1_tail = torch.cat((z1, is_c1[:-1]))
        c2_mid = torch.cat((z1, is_c2[:-1]))
        c2_tail = torch.cat((z2, is_c2[:-2]))
        in_contr = is_c1 | c1_tail | is_c2 | c2_mid | c2_tail

        cls = torch.where(
            is_space,
            0,
            torch.where(in_contr, 4, torch.where(is_letter, 1, torch.where(is_digit, 2, 3))),
        )
        cls_next = torch.cat((cls[1:], torch.zeros(1, dtype=cls.dtype, device=device)))
        is_eow = torch.where(
            cls == 2,
            torch.ones_like(is_space),
            torch.where(cls == 4, c1_tail | c2_tail, cls != cls_next),
        )

        # 3. Scatter initial CLIP byte tokens into [MAX_WORDS, MAX_WORD_LEN].
        non_space = ~is_space
        prev_ended = torch.cat((torch.ones(1, dtype=torch.bool, device=device), is_space[:-1] | is_eow[:-1]))
        word_start = non_space & prev_ended
        word_id = torch.cumsum(word_start.to(torch.int64), dim=0) - 1

        buf_idx = torch.arange(_MAX_BYTES, device=device, dtype=torch.int64)
        w_valid = word_start & (word_id < _MAX_WORDS)
        word_starts = torch.zeros((_MAX_WORDS + 1,), dtype=torch.int64, device=device)
        word_starts.scatter_(0, torch.where(w_valid, word_id, torch.full_like(word_id, _MAX_WORDS)), buf_idx)
        char_in_word = buf_idx - word_starts[word_id.clamp(0, _MAX_WORDS)]

        init_id = torch.where(is_eow, self.byte_to_eow[buf.long()], self.byte_to_mid[buf.long()])
        in_grid = (
            non_space
            & (word_id >= 0)
            & (word_id < _MAX_WORDS)
            & (char_in_word >= 0)
            & (char_in_word < _MAX_WORD_LEN)
        )
        flat_grid_idx = torch.where(
            in_grid,
            word_id * _MAX_WORD_LEN + char_in_word,
            torch.full_like(word_id, _MAX_WORDS * _MAX_WORD_LEN),
        )
        grid_ext = torch.full((_MAX_WORDS * _MAX_WORD_LEN + 1,), _PAD_TOK, dtype=torch.int32, device=device)
        grid_ext.scatter_(0, flat_grid_idx, torch.where(in_grid, init_id, torch.full_like(init_id, _PAD_TOK)))
        words = grid_ext[: _MAX_WORDS * _MAX_WORD_LEN].view(_MAX_WORDS, _MAX_WORD_LEN)

        # 4. Exact sequential minimum-rank BPE per word (all 75 words in parallel).
        cols = torch.arange(_MAX_WORD_LEN, device=device, dtype=torch.int64).unsqueeze(0)
        pad_col = torch.full((_MAX_WORDS, 1), _PAD_TOK, dtype=torch.int32, device=device)
        for _ in range(_MAX_WORD_LEN - 1):
            a = words[:, :-1]
            b = words[:, 1:]
            vp = (a < _PAD_TOK) & (b < _PAD_TOK)
            rank, merged = self._hash_lookup(
                torch.where(vp, a, torch.zeros_like(a)),
                torch.where(vp, b, torch.zeros_like(b)),
            )
            rank = torch.where(vp, rank, torch.full_like(rank, _INF_RANK))
            min_rank, best_pos = rank.min(dim=1)
            do_row = (min_rank < _INF_RANK).unsqueeze(1)
            best_col = best_pos.unsqueeze(1)
            best_merged = merged.gather(1, best_col)

            shifted = torch.cat((words[:, 1:], pad_col), dim=1)
            updated = torch.where(
                cols < best_col,
                words,
                torch.where(cols == best_col, best_merged.expand_as(words), shifted),
            )
            words = torch.where(do_row, updated, words)

        # 5. Compact first 75 tokens and frame with BOS/EOS.
        flat_w = words.reshape(-1)
        valid_tok = flat_w < _PAD_TOK
        dst_t = torch.cumsum(valid_tok.to(torch.int64), dim=0) - 1
        in_body = valid_tok & (dst_t < CLIP_BODY_LENGTH)
        body_ext = torch.full((CLIP_BODY_LENGTH + 1,), CLIP_EOS_ID, dtype=torch.int64, device=device)
        body_ext.scatter_(
            0,
            torch.where(in_body, dst_t, torch.full_like(dst_t, CLIP_BODY_LENGTH)),
            torch.where(in_body, flat_w.to(torch.int64), torch.full_like(flat_w, CLIP_EOS_ID, dtype=torch.int64)),
        )
        bos = torch.full((1,), CLIP_BOS_ID, dtype=torch.int64, device=device)
        eos = torch.full((1,), CLIP_EOS_ID, dtype=torch.int64, device=device)
        return torch.cat((bos, body_ext[:CLIP_BODY_LENGTH], eos), dim=0)

    def forward(self, raw_t5_tokens: torch.Tensor, query_lengths: torch.Tensor) -> torch.Tensor:
        """Transcode raw T5 token IDs [B, S] + query_lengths [B] -> CLIP-L token IDs [B, 77]."""
        if raw_t5_tokens.ndim != 2:
            raise ValueError(f"raw_t5_tokens must be 2D [B, S], got {tuple(raw_t5_tokens.shape)}")
        batch = int(raw_t5_tokens.shape[0])
        rows = [self._transcode_single(raw_t5_tokens[b], query_lengths[b]) for b in range(batch)]
        return torch.stack(rows, dim=0)
