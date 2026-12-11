# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable Qwen3-VL text encoder for Qwen-Image-2.1-Turbo DIFFUSION_ENCODE.

Critical numerical contract (matching official diffusers QwenImage21Pipeline):
- Emits the output of the final decoder layer (layer 35) BEFORE ``model.language_model.norm``.
  Applying the final RMSNorm drops ~2/3 of the signal and degrades typography.
- Drops the first ``drop_idx=14`` tokens corresponding to the fixed system prompt:
  ``<|im_start|>system\\nComprehend and analyze the provided prompt.<|im_end|>\\n``.
- For text-only T2I prompts, all three mRoPE axes carry identical sequential positions
  ``0..S-1``, so interleaved mRoPE reduces exactly to 1D RoPE with ``rope_theta=5_000_000``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

SYSTEM_PROMPT_DROP_TOKENS = 14


@dataclass(frozen=True)
class Qwen3VLTextConfig:
    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0

    @classmethod
    def from_file(cls, path: Path) -> Qwen3VLTextConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return cls(
            vocab_size=int(text_cfg.get("vocab_size", 151936)),
            hidden_size=int(text_cfg.get("hidden_size", 4096)),
            intermediate_size=int(text_cfg.get("intermediate_size", 12288)),
            num_hidden_layers=int(text_cfg.get("num_hidden_layers", 36)),
            num_attention_heads=int(text_cfg.get("num_attention_heads", 32)),
            num_key_value_heads=int(text_cfg.get("num_key_value_heads", 8)),
            head_dim=int(text_cfg.get("head_dim", 128)),
            rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(text_cfg.get("rope_theta", 5_000_000.0)),
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class _Qwen3VLAttention(nn.Module):
    def __init__(self, config: Qwen3VLTextConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim))


class _Qwen3VLMLP(nn.Module):
    def __init__(self, config: Qwen3VLTextConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Qwen3VLLayer(nn.Module):
    def __init__(self, config: Qwen3VLTextConfig) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _Qwen3VLAttention(config)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _Qwen3VLMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3VLTextEncoder(nn.Module):
    """Static-shape Qwen3-VL text backbone emitting pre-final-norm hidden states after drop_idx."""

    def __init__(
        self,
        config: Qwen3VLTextConfig,
        *,
        max_seq_len: int = 512,
        drop_idx: int = SYSTEM_PROMPT_DROP_TOKENS,
    ) -> None:
        super().__init__()
        if max_seq_len <= drop_idx:
            raise ValueError(f"max_seq_len ({max_seq_len}) must exceed drop_idx ({drop_idx})")
        self.config = config
        self.max_seq_len = int(max_seq_len)
        self.drop_idx = int(drop_idx)
        self.max_valid_out_len = self.max_seq_len - self.drop_idx
        # Pad emitted prefix sequence back to max_seq_len (multiple of 128) so downstream
        # DiT SDPA additive masks stay 128-aligned for cuDNN/CUTLASS FMHA kernels.
        self.max_out_len = self.max_seq_len
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_Qwen3VLLayer(config) for _ in range(config.num_hidden_layers)])

        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        positions = torch.arange(self.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().view(1, 1, self.max_seq_len, config.head_dim), persistent=False)
        self.register_buffer("rope_sin", emb.sin().view(1, 1, self.max_seq_len, config.head_dim), persistent=False)
        causal = torch.tril(torch.ones((self.max_seq_len, self.max_seq_len), dtype=torch.bool))
        self.register_buffer("causal_mask", causal.view(1, 1, self.max_seq_len, self.max_seq_len), persistent=False)
        self.register_buffer(
            "positions",
            torch.arange(self.max_seq_len, dtype=torch.int64).view(1, self.max_seq_len),
            persistent=False,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        query_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[B, S]`` token ids -> ``(prompt_embeds [B, S, H], out_len [B])``.

        Returns the unnormalized final decoder layer output with leading system tokens
        dropped, right-padded to ``max_out_len = max_seq_len`` (128-aligned), and
        out-of-range trailing slots zeroed (CUDA-graph safe, zero host sync).
        """
        b, s = token_ids.shape
        if s != self.max_seq_len:
            raise ValueError(f"Expected token_ids length {self.max_seq_len}, got {s}")
        qlen = query_lengths.reshape(b, 1).to(torch.int64)
        valid_tok = self.positions < qlen
        clamped_ids = token_ids.to(torch.int64).clamp(min=0, max=self.config.vocab_size - 1)
        safe_ids = torch.where(valid_tok, clamped_ids, torch.zeros_like(clamped_ids))
        x = self.embed_tokens(safe_ids)

        # Additive x.dtype causal mask (NOT bool!) so SM120 PyTorch SDPA dispatches
        # to fast cuDNN/CUTLASS FMHA instead of falling back to O(S^2) MATH SDPA.
        key_valid = valid_tok.view(b, 1, 1, s)
        diag = torch.eye(s, device=x.device, dtype=torch.bool).view(1, 1, s, s)
        allow = (self.causal_mask & key_valid) | diag
        zeros = torch.zeros((), device=x.device, dtype=x.dtype)
        neg_inf = torch.full((), float("-inf"), device=x.device, dtype=x.dtype)
        attn_mask = torch.where(allow, zeros, neg_inf)

        cos = self.rope_cos.to(dtype=x.dtype)
        sin = self.rope_sin.to(dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)

        # Intentionally skip model.language_model.norm (pre-final-norm contract!), drop
        # the leading system-prompt tokens, and right-pad back to max_out_len (512).
        out = F.pad(x[:, self.drop_idx :, :], (0, 0, 0, self.drop_idx))
        out_len = (
            (qlen.squeeze(1) - self.drop_idx)
            .clamp(min=1, max=self.max_valid_out_len)
            .to(torch.int32)
        )
        out_valid = (
            torch.arange(self.max_out_len, device=x.device, dtype=torch.int64).view(1, self.max_out_len)
            < out_len.view(b, 1).to(torch.int64)
        )
        out = torch.where(out_valid.unsqueeze(-1), out, torch.zeros_like(out))
        return out, out_len


def load_qwen3_vl_text_encoder(
    text_encoder_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 512,
    drop_idx: int = SYSTEM_PROMPT_DROP_TOKENS,
) -> Qwen3VLTextEncoder:
    """Load Qwen3-VL text backbone weights directly from safetensors (skipping lm_head & visual)."""
    config = Qwen3VLTextConfig.from_file(text_encoder_dir / "config.json")
    with torch.device("meta"):
        model = Qwen3VLTextEncoder(config, max_seq_len=max_seq_len, drop_idx=drop_idx)
        model = model.to(dtype=dtype)
    model = model.to_empty(device=device)

    # Re-initialize non-persistent buffers on target device
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, config.head_dim, 2, device=device, dtype=torch.float32) / config.head_dim)
    )
    pos_f = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_f, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    model.rope_cos = emb.cos().view(1, 1, max_seq_len, config.head_dim)
    model.rope_sin = emb.sin().view(1, 1, max_seq_len, config.head_dim)
    model.causal_mask = torch.tril(
        torch.ones((max_seq_len, max_seq_len), device=device, dtype=torch.bool)
    ).view(1, 1, max_seq_len, max_seq_len)
    model.positions = torch.arange(max_seq_len, device=device, dtype=torch.int64).view(1, max_seq_len)

    params = dict(model.named_parameters())
    loaded: set[str] = set()
    index_path = text_encoder_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(index["weight_map"].values()))
    else:
        shard_files = ["model.safetensors"]

    prefix = "model.language_model."
    for shard_name in shard_files:
        with safe_open(str(text_encoder_dir / shard_name), framework="pt", device=str(device)) as handle:
            for key in handle.keys():
                if not key.startswith(prefix):
                    continue
                target_key = key[len(prefix) :]
                if target_key not in params:
                    continue
                tensor = handle.get_tensor(key)
                params[target_key].data.copy_(tensor.to(dtype=dtype))
                loaded.add(target_key)

    missing = sorted(set(params.keys()) - loaded)
    if missing:
        raise RuntimeError(f"Missing Qwen3-VL text encoder weights ({len(missing)}): {missing[:8]}")

    model.eval()
    return model
