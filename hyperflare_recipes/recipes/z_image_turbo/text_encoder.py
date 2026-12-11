# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable Qwen3 text encoder for Z-Image-Turbo DIFFUSION_ENCODE."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Qwen3EncoderConfig:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_file(cls, path: Path) -> Qwen3EncoderConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(raw.get("vocab_size", 151936)),
            hidden_size=int(raw.get("hidden_size", 2560)),
            intermediate_size=int(raw.get("intermediate_size", 9728)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 36)),
            num_attention_heads=int(raw.get("num_attention_heads", 32)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [1, 1, S, D]
    return (x * cos) + (_rotate_half(x) * sin)


class _Qwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class _Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3EncoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = _Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = _Qwen3RMSNorm(self.head_dim, config.rms_norm_eps)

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


class _Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3EncoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Qwen3Layer(nn.Module):
    def __init__(self, config: Qwen3EncoderConfig) -> None:
        super().__init__()
        self.input_layernorm = _Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _Qwen3Attention(config)
        self.post_attention_layernorm = _Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _Qwen3MLP(config)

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


class Qwen3TextEncoder(nn.Module):
    """Static-shape Qwen3 encoder returning hidden states[-2] (output of penultimate layer)."""

    def __init__(
        self,
        config: Qwen3EncoderConfig,
        *,
        max_seq_len: int = 512,
        output_layer_index: int = -2,
    ) -> None:
        super().__init__()
        self.config = config
        self.max_seq_len = max_seq_len
        # HuggingFace hidden_states has length num_layers + 1:
        #   hidden_states[0] = embed_tokens(input_ids)
        #   hidden_states[k] = output of layers[k - 1]  (for 1 <= k < num_layers)
        #   hidden_states[num_layers] = norm(output of layers[num_layers - 1])
        # Therefore hidden_states[-2] is output of layers[num_layers - 2] (layer 34 of 36),
        # which requires running only layers[0 .. num_layers - 2] (35 layers) and skips layer 35 + final norm.
        resolved_index = output_layer_index if output_layer_index >= 0 else (config.num_hidden_layers + 1 + output_layer_index)
        if not (1 <= resolved_index <= config.num_hidden_layers):
            raise ValueError(f"unsupported output_layer_index={output_layer_index}")
        self.run_layers = resolved_index
        self.apply_final_norm = resolved_index == config.num_hidden_layers

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_Qwen3Layer(config) for _ in range(self.run_layers)])
        self.norm = _Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps) if self.apply_final_norm else None

        self._init_non_persistent_buffers()

    def _init_non_persistent_buffers(self) -> None:
        inv_freq = 1.0 / (
            self.config.rope_theta
            ** (torch.arange(0, self.config.head_dim, 2, dtype=torch.float32) / self.config.head_dim)
        )
        positions = torch.arange(self.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)
        causal = torch.tril(torch.ones((self.max_seq_len, self.max_seq_len), dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, input_ids: torch.Tensor, query_lengths: torch.Tensor) -> torch.Tensor:
        """Encode [B, S] token IDs with dynamic valid lengths [B] -> [B, S, hidden_size]."""
        b, s = input_ids.shape
        safe_ids = input_ids.to(torch.long).clamp(0, self.config.vocab_size - 1)
        x = self.embed_tokens(safe_ids)
        cos = self.rope_cos[:, :, :s, :].to(x.dtype)
        sin = self.rope_sin[:, :, :s, :].to(x.dtype)

        # Causal mask with right-padding masked out (valid positions 0..query_lengths[b]-1).
        pos = torch.arange(s, device=input_ids.device, dtype=torch.int64)
        valid_k = pos.unsqueeze(0) < query_lengths.to(torch.int64).unsqueeze(1)  # [B, S]
        # Ensure at least position 0 is unmasked for empty/padding rows to prevent NaN in softmax.
        valid_k = valid_k | (pos.unsqueeze(0) == 0)
        causal = self.causal_mask[:s, :s].unsqueeze(0)  # [1, S, S]
        # Allow each query position to attend to itself even if padded (prevents all-masked NaN rows).
        eye = torch.eye(s, device=input_ids.device, dtype=torch.bool).unsqueeze(0)
        mask = (causal & valid_k.unsqueeze(1)) | eye  # [B, S, S]
        attn_mask = torch.where(mask.unsqueeze(1), 0.0, float("-inf")).to(x.dtype)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x


def load_qwen3_text_encoder(
    text_encoder_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
    max_seq_len: int = 512,
    output_layer_index: int = -2,
) -> Qwen3TextEncoder:
    """Load Qwen3 text encoder weights directly from sharded safetensors."""
    config = Qwen3EncoderConfig.from_file(text_encoder_dir / "config.json")
    with torch.device("meta"):
        model = Qwen3TextEncoder(
            config,
            max_seq_len=max_seq_len,
            output_layer_index=output_layer_index,
        )
    index_path = text_encoder_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    expected_keys = set(model.state_dict().keys())
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for raw_key, shard_name in weight_map.items():
        if not raw_key.startswith("model."):
            continue
        local_key = raw_key[len("model."):]
        if local_key in expected_keys:
            by_shard.setdefault(shard_name, []).append((raw_key, local_key))

    state_dict: dict[str, torch.Tensor] = {}
    for shard_name, entries in sorted(by_shard.items()):
        with safe_open(text_encoder_dir / shard_name, framework="pt", device="cpu") as f:
            for raw_key, local_key in entries:
                state_dict[local_key] = f.get_tensor(raw_key).to(dtype=dtype)

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"Qwen3TextEncoder weight mismatch: missing={missing}, unexpected={unexpected}")
    # Materialize non-persistent FP32 RoPE and bool causal mask buffers on CPU before moving to device.
    model._init_non_persistent_buffers()
    return model.to(device=device).eval()
