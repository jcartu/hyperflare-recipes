# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable QwenImage21Transformer2DModel with prefix KV caching.

Implements the official Qwen-Image-2.1-Turbo 7B single-stream block-causal DiT:
- Zero-centered RMSNorm (``weight + 1`` in FP32) inside ``txt_in``; standard RMSNorm on Q/K;
  non-affine LayerNorm on ``img_norm1``, ``img_norm2``, and ``norm_out``.
- Single shared modulation ``Linear(SiLU(temb)) -> 4 * 4096`` ([scale1, gate1, scale2, gate2])
  with scale-only modulation ``x * (1 + scale)`` and ``tanh(gate)`` residuals across all 32 blocks.
- ``causal_condition=True``: prefix tokens modulate from ``t = 0`` and attend strictly causally
  (for text), enabling one-shot prefix KV prefill inside ``DIFFUSION_ENCODE`` and target-only
  bidirectional SDPA across all 8 ``DIFFUSION_DENOISE`` steps.
- 3-axis RoPE ``(16, 56, 56)`` with ``theta=10000``, dynamic target frame position ``cap_len``,
  and centered 2D spatial grid computed on-device without host synchronization.
- Exact 8-step Turbo ``sample_sigmas`` FlowMatch Euler update in FP32 (``CFG = 1.0``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

# 8-step distilled FlowMatch Euler sigmas from Qwen/Qwen-Image-2.1-Turbo@fc13ba19.
DEFAULT_TURBO_SIGMAS: tuple[float, ...] = (
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
)
_ROPE_SPATIAL_OFFSET = 1024
_ROPE_SPATIAL_SIZE = 2048  # covers [-1024, 1023]
_ROPE_FRAME_SIZE = 8192


@dataclass(frozen=True)
class QwenImage21TransformerConfig:
    in_channels: int = 64
    out_channels: int = 64
    patch_size: int = 1
    num_layers: int = 32
    num_attention_heads: int = 32
    attention_head_dim: int = 128
    context_in_dim: int = 4096
    mlp_ratio: int = 3
    axes_dims_rope: tuple[int, int, int] = (16, 56, 56)
    eps: float = 1e-6
    causal_condition: bool = True
    sample_sigmas: tuple[float, ...] = DEFAULT_TURBO_SIGMAS

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_snapshot(cls, snapshot: Path) -> QwenImage21TransformerConfig:
        raw = json.loads((snapshot / "transformer" / "config.json").read_text(encoding="utf-8"))
        model_index_path = snapshot / "model_index.json"
        sigmas = DEFAULT_TURBO_SIGMAS
        if model_index_path.exists():
            mi = json.loads(model_index_path.read_text(encoding="utf-8"))
            if isinstance(mi.get("sample_sigmas"), list) and mi["sample_sigmas"]:
                sigmas = tuple(float(v) for v in mi["sample_sigmas"])
                if len(sigmas) != len(DEFAULT_TURBO_SIGMAS):
                    raise ValueError(
                        f"Qwen-Image-2.1-Turbo requires {len(DEFAULT_TURBO_SIGMAS)} sample_sigmas, "
                        f"got {len(sigmas)} in {model_index_path}"
                    )
        return cls(
            in_channels=int(raw.get("in_channels", 64)),
            out_channels=int(raw.get("out_channels") or raw.get("in_channels", 64)),
            patch_size=int(raw.get("patch_size", 1)),
            num_layers=int(raw.get("num_layers", 32)),
            num_attention_heads=int(raw.get("num_attention_heads", 32)),
            attention_head_dim=int(raw.get("attention_head_dim", 128)),
            context_in_dim=int(raw.get("context_in_dim", 4096)),
            mlp_ratio=int(raw.get("mlp_ratio", 3)),
            axes_dims_rope=tuple(int(v) for v in raw.get("axes_dims_rope", (16, 56, 56))),
            eps=float(raw.get("eps", 1e-6)),
            causal_condition=bool(raw.get("causal_condition", True)),
            sample_sigmas=sigmas,
        )


def _apply_complex_rope_real(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply complex-pair RoPE in real FP32 arithmetic matching ``apply_rotary_emb_qwen(use_real=False)``.

    ``x`` has shape ``[B, S, H, D]``; ``cos`` and ``sin`` have shape ``[1, S, 1, D // 2]``.
    """
    x_f = x.to(torch.float32).view(*x.shape[:-1], -1, 2)
    xr = x_f[..., 0]
    xi = x_f[..., 1]
    out_r = xr * cos - xi * sin
    out_i = xr * sin + xi * cos
    return torch.stack((out_r, out_i), dim=-1).flatten(-2).to(x.dtype)


def _rope_cos_sin(index: torch.Tensor, dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / torch.pow(theta, torch.arange(0, dim, 2, device=index.device, dtype=torch.float32) / dim)
    angles = torch.outer(index.to(torch.float32), inv_freq)
    return torch.cos(angles), torch.sin(angles)


class _RMSNorm(nn.Module):
    """Standard RMSNorm matching diffusers ``RMSNorm`` (FP32 variance, affine weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.to(torch.float32)
        rrms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rrms).to(x.dtype) * self.weight


class _ZeroCenterRMSNorm(nn.Module):
    """Exact ``QwenImage21ZeroCenterRMSNorm``: effective scale is ``weight.float() + 1`` in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.to(torch.float32)
        rrms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rrms * (self.weight.to(torch.float32) + 1.0)).to(x.dtype)


class _TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_norm = _ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class _TimestepEmbedder(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _TimeTextEmbed(nn.Module):
    """Exact ``QwenImage21TimestepProjEmbeddings`` (cos first, sin second, time_factor=1000)."""

    def __init__(self, embedding_dim: int, timestep_dim: int = 256, max_period: int = 10000) -> None:
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = 1000.0
        half = timestep_dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)
        self.timestep_embedder = _TimestepEmbedder(timestep_dim, embedding_dim)

    def forward(self, timestep: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        t = self.time_factor * timestep.to(torch.float32)
        args = t[:, None] * self.freqs[None]
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        return self.timestep_embedder(emb.to(dtype=target_dtype))


class _SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


class _AdaLayerNormContinuous(nn.Module):
    """Final scale-only adaptive LayerNorm matching ``QwenImage21AdaLayerNormContinuous``."""

    def __init__(self, embedding_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.linear = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale = self.linear(F.silu(temb).to(x.dtype)).unsqueeze(1)
        normed = F.layer_norm(x, (x.shape[-1],), eps=self.eps)
        return normed * (1.0 + scale)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=False)])
        self.norm_q = _RMSNorm(head_dim, eps=eps)
        self.norm_k = _RMSNorm(head_dim, eps=eps)

    def _qkv(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = hidden_states.shape
        q = self.to_q(hidden_states).view(b, s, self.heads, self.head_dim)
        k = self.to_k(hidden_states).view(b, s, self.heads, self.head_dim)
        v = self.to_v(hidden_states).view(b, s, self.heads, self.head_dim)
        q = self.norm_q(q).to(v.dtype)
        k = self.norm_k(k).to(v.dtype)
        q = _apply_complex_rope_real(q, cos, sin)
        k = _apply_complex_rope_real(k, cos, sin)
        return q, k, v

    def forward_prefix(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run causal prefix self-attention and return ``(out, k_post_rope, v)``."""
        q, k, v = self._qkv(hidden_states, cos, sin)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
        )
        out = out.transpose(1, 2).contiguous().flatten(2, 3)
        return self.to_out[0](out), k, v

    def forward_cached(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run target-only bidirectional attention over ``[cached_prefix_kv, target_kv]``."""
        q, k, v = self._qkv(hidden_states, cos, sin)
        full_k = torch.cat((cached_k, k), dim=1)
        full_v = torch.cat((cached_v, v), dim=1)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            full_k.transpose(1, 2),
            full_v.transpose(1, 2),
            attn_mask=attn_mask,
        )
        out = out.transpose(1, 2).contiguous().flatten(2, 3)
        return self.to_out[0](out)


class _TransformerBlock(nn.Module):
    def __init__(self, config: QwenImage21TransformerConfig) -> None:
        super().__init__()
        self.eps = config.eps
        self.attn = _Attention(
            dim=config.inner_dim,
            heads=config.num_attention_heads,
            head_dim=config.attention_head_dim,
            eps=config.eps,
        )
        self.img_mlp = _SwiGLU(config.inner_dim, config.inner_dim * config.mlp_ratio)

    def forward_prefix(
        self,
        x: torch.Tensor,
        scale1: torch.Tensor,
        gate1_tanh: torch.Tensor,
        scale2: torch.Tensor,
        gate2_tanh: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n1 = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * (1.0 + scale1)
        attn_out, k_out, v_out = self.attn.forward_prefix(n1, cos, sin, attn_mask)
        x = x + gate1_tanh * attn_out
        n2 = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * (1.0 + scale2)
        x = x + gate2_tanh * self.img_mlp(n2)
        return x, k_out, v_out

    def forward_cached(
        self,
        x: torch.Tensor,
        scale1: torch.Tensor,
        gate1_tanh: torch.Tensor,
        scale2: torch.Tensor,
        gate2_tanh: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        n1 = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * (1.0 + scale1)
        attn_out = self.attn.forward_cached(n1, cos, sin, cached_k, cached_v, attn_mask)
        x = x + gate1_tanh * attn_out
        n2 = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * (1.0 + scale2)
        x = x + gate2_tanh * self.img_mlp(n2)
        return x


class QwenImage21Transformer(nn.Module):
    """Single-stream Qwen-Image-2.1 DiT supporting split prefix-KV prefill + cached denoise."""

    def __init__(
        self,
        config: QwenImage21TransformerConfig,
        *,
        max_prefix_tokens: int = 512,
    ) -> None:
        super().__init__()
        self.config = config
        self.max_prefix_tokens = int(max_prefix_tokens)
        self.inner_dim = config.inner_dim

        self.time_text_embed = _TimeTextEmbed(self.inner_dim)
        self.txt_in = _TextProjection(config.context_in_dim, self.inner_dim, eps=config.eps)
        self.img_in = nn.Linear(config.in_channels * config.patch_size * config.patch_size, self.inner_dim, bias=False)
        # Match checkpoint key `modulation.1.weight` (index 0 is SiLU)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))
        self.transformer_blocks = nn.ModuleList([_TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm_out = _AdaLayerNormContinuous(self.inner_dim, eps=config.eps)
        self.proj_out = nn.Linear(self.inner_dim, config.patch_size * config.patch_size * config.out_channels, bias=False)

        self._init_buffers(device=torch.device("cpu"))

    def _init_buffers(self, *, device: torch.device) -> None:
        d_f, d_h, d_w = self.config.axes_dims_rope
        frame_pos = torch.arange(_ROPE_FRAME_SIZE, device=device, dtype=torch.int64)
        spatial_pos = torch.arange(
            -_ROPE_SPATIAL_OFFSET,
            _ROPE_SPATIAL_SIZE - _ROPE_SPATIAL_OFFSET,
            device=device,
            dtype=torch.int64,
        )
        f_cos, f_sin = _rope_cos_sin(frame_pos, d_f)
        h_cos, h_sin = _rope_cos_sin(spatial_pos, d_h)
        w_cos, w_sin = _rope_cos_sin(spatial_pos, d_w)
        # Precomputed text prefix RoPE for positions 0..max_prefix_tokens-1 (all 3 axes = pos)
        t_pos = torch.arange(self.max_prefix_tokens, device=device, dtype=torch.int64)
        tf_c, tf_s = _rope_cos_sin(t_pos, d_f)
        th_c, th_s = _rope_cos_sin(t_pos, d_h)
        tw_c, tw_s = _rope_cos_sin(t_pos, d_w)
        prefix_cos = torch.cat((tf_c, th_c, tw_c), dim=-1).view(1, self.max_prefix_tokens, 1, -1)
        prefix_sin = torch.cat((tf_s, th_s, tw_s), dim=-1).view(1, self.max_prefix_tokens, 1, -1)

        causal = torch.tril(torch.ones((self.max_prefix_tokens, self.max_prefix_tokens), device=device, dtype=torch.bool))
        sigmas_full = torch.tensor((*self.config.sample_sigmas, 0.0), device=device, dtype=torch.float32)

        self.register_buffer("rope_frame_cos", f_cos, persistent=False)
        self.register_buffer("rope_frame_sin", f_sin, persistent=False)
        self.register_buffer("rope_h_cos", h_cos, persistent=False)
        self.register_buffer("rope_h_sin", h_sin, persistent=False)
        self.register_buffer("rope_w_cos", w_cos, persistent=False)
        self.register_buffer("rope_w_sin", w_sin, persistent=False)
        self.register_buffer("prefix_rope_cos", prefix_cos, persistent=False)
        self.register_buffer("prefix_rope_sin", prefix_sin, persistent=False)
        self.register_buffer(
            "prefix_causal",
            causal.view(1, 1, self.max_prefix_tokens, self.max_prefix_tokens),
            persistent=False,
        )
        self.register_buffer(
            "prefix_positions",
            torch.arange(self.max_prefix_tokens, device=device, dtype=torch.int64).view(1, self.max_prefix_tokens),
            persistent=False,
        )
        self.register_buffer("turbo_sigmas", sigmas_full, persistent=False)

    def _split_modulation(self, mod: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scale1, gate1, scale2, gate2 = mod.chunk(4, dim=-1)
        return (
            scale1.unsqueeze(1),
            gate1.tanh().unsqueeze(1),
            scale2.unsqueeze(1),
            gate2.tanh().unsqueeze(1),
        )

    def prefill_prefix_kv(
        self,
        prompt_embeds: torch.Tensor,
        cap_len: torch.Tensor,
        *,
        dest_k: torch.Tensor | None = None,
        dest_v: torch.Tensor | None = None,
        state_idx: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Run one-shot ``t = 0`` DiT prefill over text prefix tokens inside ``DIFFUSION_ENCODE``.

        Args:
            prompt_embeds: ``[B, MAX_PREFIX, 4096]`` pre-final-norm text embeddings.
            cap_len: ``[B]`` valid text token count after dropping leading system tokens.

        Returns:
            ``(k_cache, v_cache)`` each ``[B, num_layers, MAX_PREFIX, num_heads, head_dim]``.
        """
        b, s, _ = prompt_embeds.shape
        if s != self.max_prefix_tokens:
            raise ValueError(f"Expected prefix length {self.max_prefix_tokens}, got {s}")
        x = self.txt_in(prompt_embeds)
        t_zero = torch.zeros((b,), device=x.device, dtype=torch.float32)
        temb = self.time_text_embed(t_zero, x.dtype)
        scale1, gate1_t, scale2, gate2_t = self._split_modulation(self.modulation(temb))

        valid_k = self.prefix_positions < cap_len.reshape(b, 1).to(torch.int64)
        diag = torch.eye(s, device=x.device, dtype=torch.bool).view(1, 1, s, s)
        allow = (self.prefix_causal & valid_k.view(b, 1, 1, s)) | diag
        zeros = torch.zeros((), device=x.device, dtype=x.dtype)
        neg_inf = torch.full((), float("-inf"), device=x.device, dtype=x.dtype)
        attn_mask = torch.where(allow, zeros, neg_inf)

        streaming = dest_k is not None and dest_v is not None and state_idx is not None and active is not None
        if streaming:
            active_mask = active.view(1, 1, 1, 1)
            for layer_idx, block in enumerate(self.transformer_blocks):
                x, k_l, v_l = block.forward_prefix(
                    x,
                    scale1,
                    gate1_t,
                    scale2,
                    gate2_t,
                    self.prefix_rope_cos,
                    self.prefix_rope_sin,
                    attn_mask,
                )
                k_dst = dest_k[:, layer_idx]
                v_dst = dest_v[:, layer_idx]
                cur_k = k_dst.index_select(0, state_idx)
                cur_v = v_dst.index_select(0, state_idx)
                k_dst.index_copy_(0, state_idx, torch.where(active_mask, k_l.to(dest_k.dtype), cur_k))
                v_dst.index_copy_(0, state_idx, torch.where(active_mask, v_l.to(dest_v.dtype), cur_v))
            return None, None

        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for block in self.transformer_blocks:
            x, k_l, v_l = block.forward_prefix(
                x,
                scale1,
                gate1_t,
                scale2,
                gate2_t,
                self.prefix_rope_cos,
                self.prefix_rope_sin,
                attn_mask,
            )
            ks.append(k_l)
            vs.append(v_l)

        return torch.stack(ks, dim=1), torch.stack(vs, dim=1)

    def _target_rope(
        self,
        patch_tokens: int,
        cap_len: torch.Tensor,
        image_width: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build 3-axis target-image RoPE dynamically from device ``cap_len`` & ``image_width``."""
        device = cap_len.device
        # Frame axis sits at position == valid text length (matching diffusers B=1 layout).
        f_idx = cap_len.reshape(1).to(torch.int64).clamp(min=0, max=_ROPE_FRAME_SIZE - 1)
        f_cos = self.rope_frame_cos.index_select(0, f_idx).expand(patch_tokens, -1)
        f_sin = self.rope_frame_sin.index_select(0, f_idx).expand(patch_tokens, -1)

        w_lat = (image_width.reshape(1).to(torch.int64) // 16).clamp(min=1, max=patch_tokens)
        h_lat = torch.div(patch_tokens, w_lat, rounding_mode="floor").clamp(min=1)
        idx = torch.arange(patch_tokens, device=device, dtype=torch.int64)
        h_pos = torch.div(idx, w_lat, rounding_mode="floor") - (h_lat - torch.div(h_lat, 2, rounding_mode="floor"))
        w_pos = torch.remainder(idx, w_lat) - (w_lat - torch.div(w_lat, 2, rounding_mode="floor"))

        h_idx = (h_pos + _ROPE_SPATIAL_OFFSET).clamp(min=0, max=_ROPE_SPATIAL_SIZE - 1)
        w_idx = (w_pos + _ROPE_SPATIAL_OFFSET).clamp(min=0, max=_ROPE_SPATIAL_SIZE - 1)
        h_cos = self.rope_h_cos.index_select(0, h_idx)
        h_sin = self.rope_h_sin.index_select(0, h_idx)
        w_cos = self.rope_w_cos.index_select(0, w_idx)
        w_sin = self.rope_w_sin.index_select(0, w_idx)

        cos = torch.cat((f_cos, h_cos, w_cos), dim=-1).view(1, patch_tokens, 1, -1)
        sin = torch.cat((f_sin, h_sin, w_sin), dim=-1).view(1, patch_tokens, 1, -1)
        return cos, sin

    def _sigmas_for_step(
        self,
        step_index: torch.Tensor,
        step_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve ``(sigma_cur, sigma_next)`` from the distilled 8-step Turbo schedule without host sync."""
        del step_count  # Contract pins min_steps == max_steps == len(sample_sigmas) (8-step Turbo schedule).
        n_turbo = len(self.config.sample_sigmas)
        idx_clamped = step_index.reshape(1).to(torch.int64).clamp(min=0, max=n_turbo - 1)
        return self.turbo_sigmas.index_select(0, idx_clamped), self.turbo_sigmas.index_select(0, idx_clamped + 1)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cap_len: torch.Tensor,
        timestep: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """Run target-only 32-block cached DiT forward -> velocity prediction ``[B, N, 64]``."""
        b, n_target, _ = latents.shape
        dtype = self.img_in.weight.dtype
        x = self.img_in(latents.to(dtype))
        temb = self.time_text_embed(timestep, dtype)
        scale1, gate1_t, scale2, gate2_t = self._split_modulation(self.modulation(temb))

        cos, sin = self._target_rope(n_target, cap_len, image_width)

        # Additive x.dtype key mask (128-aligned, NOT bool!) so SM120 PyTorch SDPA
        # dispatches to fast cuDNN/CUTLASS FMHA across all 32 blocks.
        prefix_valid = self.prefix_positions < cap_len.reshape(b, 1).to(torch.int64)
        target_valid = torch.ones((b, n_target), device=x.device, dtype=torch.bool)
        allow = torch.cat((prefix_valid, target_valid), dim=1).view(b, 1, 1, self.max_prefix_tokens + n_target)
        zeros = torch.zeros((), device=x.device, dtype=x.dtype)
        neg_inf = torch.full((), float("-inf"), device=x.device, dtype=x.dtype)
        attn_mask = torch.where(allow, zeros, neg_inf).expand(b, 1, n_target, self.max_prefix_tokens + n_target)

        for layer_idx, block in enumerate(self.transformer_blocks):
            x = block.forward_cached(
                x,
                scale1,
                gate1_t,
                scale2,
                gate2_t,
                cos,
                sin,
                k_cache[:, layer_idx],
                v_cache[:, layer_idx],
                attn_mask,
            )

        x = self.norm_out(x, temb)
        return self.proj_out(x)

    def denoise_step(
        self,
        latents_f32: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cap_len: torch.Tensor,
        step_index: torch.Tensor,
        step_count: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """One FlowMatch Euler denoising step in FP32: ``x_next = x + (sigma_next - sigma) * v``."""
        sigma_cur, sigma_next = self._sigmas_for_step(step_index, step_count)
        noise_pred = self.predict_velocity(
            latents_f32,
            k_cache,
            v_cache,
            cap_len,
            sigma_cur,
            image_width,
        )
        dt = (sigma_next - sigma_cur).view(-1, 1, 1)
        return latents_f32.to(torch.float32) + dt * noise_pred.to(torch.float32)


def unpack_latents(latents: torch.Tensor, *, height_lat: int, width_lat: int) -> torch.Tensor:
    """Unpack ``[B, H_lat * W_lat, C]`` -> ``[B, C, H_lat, W_lat]`` (patch_size = 1)."""
    b, _, c = latents.shape
    return latents.transpose(1, 2).reshape(b, c, height_lat, width_lat).contiguous()


def load_qwen_image21_transformer(
    snapshot: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
    max_prefix_tokens: int = 512,
) -> QwenImage21Transformer:
    """Load QwenImage21Transformer2DModel weights directly from safetensors shards."""
    config = QwenImage21TransformerConfig.from_snapshot(snapshot)
    with torch.device("meta"):
        model = QwenImage21Transformer(config, max_prefix_tokens=max_prefix_tokens)
        model = model.to(dtype=dtype)
    model = model.to_empty(device=device)
    model._init_buffers(device=torch.device(device))

    # Re-initialize timestep freqs buffer on target device (not touched by _init_buffers)
    half = model.time_text_embed.timestep_dim // 2
    model.time_text_embed.freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=device, dtype=torch.float32) / half
    )

    params = dict(model.named_parameters())
    loaded: set[str] = set()
    t_dir = snapshot / "transformer"
    index_path = t_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(index["weight_map"].values()))
    else:
        shard_files = ["diffusion_pytorch_model.safetensors"]

    for shard_name in shard_files:
        with safe_open(str(t_dir / shard_name), framework="pt", device=str(device)) as handle:
            for key in handle.keys():
                if key not in params:
                    continue
                tensor = handle.get_tensor(key)
                params[key].data.copy_(tensor.to(dtype=dtype))
                loaded.add(key)

    missing = sorted(set(params.keys()) - loaded)
    if missing:
        raise RuntimeError(f"Missing QwenImage21 transformer weights ({len(missing)}): {missing[:8]}")

    model.eval()
    return model
