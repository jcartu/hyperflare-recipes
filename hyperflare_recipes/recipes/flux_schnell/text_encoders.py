# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone CLIP-L and T5-XXL text encoders for black-forest-labs/FLUX.1-schnell."""

from __future__ import annotations

import math
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from .clip_bpe import T5ToClipBpeTranscoder
from .config import ClipTextConfig, T5EncoderConfig


def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


class _ClipSelfAttention(nn.Module):
    def __init__(self, config: ClipTextConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, s, d))


class _ClipMLP(nn.Module):
    def __init__(self, config: ClipTextConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(_quick_gelu(self.fc1(x)))


class _ClipEncoderLayer(nn.Module):
    def __init__(self, config: ClipTextConfig) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = _ClipSelfAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = _ClipMLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class ClipTextEncoder(nn.Module):
    """Exact CLIPTextModel returning pooler_output [B, 768] at the first EOS token."""

    def __init__(self, config: ClipTextConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layers = nn.ModuleList([_ClipEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = int(input_ids.shape[1])
        h = self.token_embedding(input_ids) + self.position_embedding(self.position_ids[:, :seq_len])
        for layer in self.layers:
            h = layer(h)
        h = self.final_layer_norm(h)
        eos_indices = input_ids.to(torch.int64).argmax(dim=-1)
        batch_idx = torch.arange(input_ids.shape[0], device=input_ids.device, dtype=torch.int64)
        return h[batch_idx, eos_indices]


def load_clip_text_encoder(
    text_encoder_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
) -> ClipTextEncoder:
    """Load CLIP-L text encoder weights directly from safetensors with strict verification."""
    config = ClipTextConfig.from_file(text_encoder_dir / "config.json")
    target_device = torch.device(device)
    with torch.device("meta"):
        model = ClipTextEncoder(config)
    state_dict: dict[str, torch.Tensor] = {}
    with safe_open(text_encoder_dir / "model.safetensors", framework="pt", device="cpu") as sf:
        for key in sf.keys():
            if key == "text_model.embeddings.token_embedding.weight":
                state_dict["token_embedding.weight"] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
            elif key == "text_model.embeddings.position_embedding.weight":
                state_dict["position_embedding.weight"] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
            elif key.startswith("text_model.encoder.layers."):
                state_dict[key[len("text_model.encoder.") :]] = sf.get_tensor(key).to(
                    device=target_device, dtype=dtype
                )
            elif key.startswith("text_model.final_layer_norm."):
                state_dict[key[len("text_model.") :]] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"ClipTextEncoder weight mismatch: missing={missing}, unexpected={unexpected}")
    model.position_ids = torch.arange(
        config.max_position_embeddings, dtype=torch.long, device=target_device
    ).unsqueeze(0)
    return model.eval()


def _t5_relative_position_bucket(
    relative_position: torch.Tensor,
    *,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> torch.Tensor:
    """Exact bidirectional T5 relative position bucket mapping."""
    half_buckets = num_buckets // 2
    relative_buckets = (relative_position > 0).to(torch.long) * half_buckets
    abs_pos = torch.abs(relative_position)
    max_exact = half_buckets // 2
    is_small = abs_pos < max_exact
    large_val = max_exact + (
        torch.log(abs_pos.clamp(min=1).float() / max_exact)
        / math.log(max_distance / max_exact)
        * (half_buckets - max_exact)
    ).to(torch.long)
    large_val = torch.minimum(large_val, torch.full_like(large_val, half_buckets - 1))
    return relative_buckets + torch.where(is_small, abs_pos, large_val)


class _T5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        return self.weight * normed.to(self.weight.dtype)


class _T5SelfAttention(nn.Module):
    def __init__(self, config: T5EncoderConfig, *, has_relative_attention_bias: bool) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.d_kv
        inner_dim = config.num_heads * config.d_kv
        self.q = nn.Linear(config.d_model, inner_dim, bias=False)
        self.k = nn.Linear(config.d_model, inner_dim, bias=False)
        self.v = nn.Linear(config.d_model, inner_dim, bias=False)
        self.o = nn.Linear(inner_dim, config.d_model, bias=False)
        self.relative_attention_bias = (
            nn.Embedding(config.relative_attention_num_buckets, config.num_heads)
            if has_relative_attention_bias
            else None
        )

    def forward(self, x: torch.Tensor, position_bias: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        # Critical T5 invariant: T5Attention uses unscaled dot product (scale=1.0),
        # and FluxPipeline passes NO attention_mask (all 256 tokens attend bidirectionally).
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=position_bias, scale=1.0)
        return self.o(out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim))


class _T5GatedFFN(nn.Module):
    def __init__(self, config: T5EncoderConfig) -> None:
        super().__init__()
        self.wi_0 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wi_1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(F.gelu(self.wi_0(x), approximate="tanh") * self.wi_1(x))


class _T5Block(nn.Module):
    def __init__(self, config: T5EncoderConfig, *, has_relative_attention_bias: bool) -> None:
        super().__init__()
        self.norm1 = _T5RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.attn = _T5SelfAttention(config, has_relative_attention_bias=has_relative_attention_bias)
        self.norm2 = _T5RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.ffn = _T5GatedFFN(config)

    def forward(self, x: torch.Tensor, position_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), position_bias)
        x = x + self.ffn(self.norm2(x))
        return x


class T5TextEncoder(nn.Module):
    """Exact T5-XXL encoder matching FluxPipeline._get_t5_prompt_embeds (no attention mask, scale=1.0)."""

    def __init__(self, config: T5EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [_T5Block(config, has_relative_attention_bias=(i == 0)) for i in range(config.num_layers)]
        )
        self.final_layer_norm = _T5RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        pos = torch.arange(config.max_sequence_length, dtype=torch.long)
        rel_pos = pos[None, :] - pos[:, None]  # memory_position - query_position
        buckets = _t5_relative_position_bucket(
            rel_pos,
            num_buckets=config.relative_attention_num_buckets,
            max_distance=config.relative_attention_max_distance,
        )
        self.register_buffer("relative_position_buckets", buckets, persistent=False)

    def _compute_position_bias(self, seq_len: int) -> torch.Tensor:
        bias_table = self.blocks[0].attn.relative_attention_bias
        assert bias_table is not None
        buckets = self.relative_position_buckets[:seq_len, :seq_len]
        # [S, S, H] -> [1, H, S, S]
        return bias_table(buckets).permute(2, 0, 1).unsqueeze(0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = int(input_ids.shape[1])
        h = self.shared(input_ids)
        position_bias = self._compute_position_bias(seq_len).to(dtype=h.dtype)
        for block in self.blocks:
            h = block(h, position_bias)
        return self.final_layer_norm(h)


def load_t5_text_encoder(
    text_encoder_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
    max_sequence_length: int = 256,
) -> T5TextEncoder:
    """Load T5-XXL encoder weights directly from sharded safetensors with strict verification."""
    config = T5EncoderConfig.from_file(
        text_encoder_dir / "config.json",
        max_sequence_length=max_sequence_length,
    )
    target_device = torch.device(device)
    with torch.device("meta"):
        model = T5TextEncoder(config)
    state_dict: dict[str, torch.Tensor] = {}
    shard_paths = sorted(text_encoder_dir.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No T5 safetensors shards found under {text_encoder_dir}")
    for shard in shard_paths:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if key in ("shared.weight", "encoder.embed_tokens.weight"):
                    state_dict["shared.weight"] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
                elif key == "encoder.final_layer_norm.weight":
                    state_dict["final_layer_norm.weight"] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
                elif key.startswith("encoder.block."):
                    parts = key.split(".")
                    idx = parts[2]
                    sub = ".".join(parts[3:])
                    if sub == "layer.0.layer_norm.weight":
                        state_dict[f"blocks.{idx}.norm1.weight"] = sf.get_tensor(key).to(
                            device=target_device, dtype=dtype
                        )
                    elif sub.startswith("layer.0.SelfAttention."):
                        tail = sub[len("layer.0.SelfAttention.") :]
                        state_dict[f"blocks.{idx}.attn.{tail}"] = sf.get_tensor(key).to(
                            device=target_device, dtype=dtype
                        )
                    elif sub == "layer.1.layer_norm.weight":
                        state_dict[f"blocks.{idx}.norm2.weight"] = sf.get_tensor(key).to(
                            device=target_device, dtype=dtype
                        )
                    elif sub.startswith("layer.1.DenseReluDense."):
                        tail = sub[len("layer.1.DenseReluDense.") :]
                        state_dict[f"blocks.{idx}.ffn.{tail}"] = sf.get_tensor(key).to(
                            device=target_device, dtype=dtype
                        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"T5TextEncoder weight mismatch: missing={missing}, unexpected={unexpected}")
    pos = torch.arange(config.max_sequence_length, dtype=torch.long, device=target_device)
    rel_pos = pos[None, :] - pos[:, None]
    model.relative_position_buckets = _t5_relative_position_bucket(
        rel_pos,
        num_buckets=config.relative_attention_num_buckets,
        max_distance=config.relative_attention_max_distance,
    )
    return model.eval()


class FluxDualTextEncoder(nn.Module):
    """Combined T5-XXL + in-graph GPU CLIP-BPE transcoder + CLIP-L encoder for DIFFUSION_ENCODE."""

    def __init__(
        self,
        t5: T5TextEncoder,
        clip_bpe: T5ToClipBpeTranscoder,
        clip: ClipTextEncoder,
    ) -> None:
        super().__init__()
        self.t5 = t5
        self.clip_bpe = clip_bpe
        self.clip = clip
        self.max_t5_length = t5.config.max_sequence_length
        self.t5_eos_id = t5.config.eos_token_id
        self.t5_pad_id = t5.config.pad_token_id

    def prepare_t5_ids(self, raw_t5_tokens: torch.Tensor, query_lengths: torch.Tensor) -> torch.Tensor:
        """Append T5 EOS (1) at min(query_len, S-1) and pad remaining slots with PAD (0)."""
        device = raw_t5_tokens.device
        seq_len = int(raw_t5_tokens.shape[1])
        pos = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
        qlen = query_lengths.to(torch.int64).clamp(0, seq_len - 1).unsqueeze(1)
        raw_i64 = raw_t5_tokens.to(torch.int64).clamp(0, self.t5.config.vocab_size - 1)
        return torch.where(
            pos < qlen,
            raw_i64,
            torch.where(
                pos == qlen,
                torch.full_like(raw_i64, self.t5_eos_id),
                torch.full_like(raw_i64, self.t5_pad_id),
            ),
        )

    def forward(
        self,
        raw_t5_tokens: torch.Tensor,
        query_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode raw T5 tokens [B, 256] -> (t5_embeds [B, 256, 4096], clip_pool [B, 768])."""
        t5_ids = self.prepare_t5_ids(raw_t5_tokens, query_lengths)
        t5_embeds = self.t5(t5_ids)
        clip_ids = self.clip_bpe(raw_t5_tokens, query_lengths)
        clip_pool = self.clip(clip_ids)
        return t5_embeds, clip_pool


def load_flux_text_encoders(
    snapshot: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
    max_sequence_length: int = 256,
) -> FluxDualTextEncoder:
    """Load T5-XXL, in-graph GPU CLIP-BPE transcoder, and CLIP-L from a FLUX.1-schnell snapshot."""
    snapshot = Path(snapshot)
    t5 = load_t5_text_encoder(
        snapshot / "text_encoder_2",
        device=device,
        dtype=dtype,
        max_sequence_length=max_sequence_length,
    )
    clip = load_clip_text_encoder(
        snapshot / "text_encoder",
        device=device,
        dtype=dtype,
    )
    clip_bpe = T5ToClipBpeTranscoder.from_snapshot(snapshot, device=device)
    return FluxDualTextEncoder(t5, clip_bpe, clip).eval()
