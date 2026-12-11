# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable ZImageTransformer2DModel for Flare diffusion graphs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32


@dataclass(frozen=True)
class ZImageTransformerConfig:
    in_channels: int = 16
    patch_size: int = 2
    f_patch_size: int = 1
    dim: int = 3840
    n_layers: int = 30
    n_refiner_layers: int = 2
    n_heads: int = 30
    n_kv_heads: int = 30
    norm_eps: float = 1e-5
    qk_norm: bool = True
    cap_feat_dim: int = 2560
    rope_theta: float = 256.0
    t_scale: float = 1000.0
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    axes_lens: tuple[int, int, int] = (1536, 512, 512)
    shift: float = 3.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def patch_dim(self) -> int:
        return self.f_patch_size * self.patch_size * self.patch_size * self.in_channels

    @classmethod
    def from_files(cls, transformer_config_path: Path, scheduler_config_path: Path | None = None) -> ZImageTransformerConfig:
        raw = json.loads(transformer_config_path.read_text(encoding="utf-8"))
        shift = 3.0
        if scheduler_config_path is not None and scheduler_config_path.exists():
            sched = json.loads(scheduler_config_path.read_text(encoding="utf-8"))
            shift = float(sched.get("shift", 3.0))
        return cls(
            in_channels=int(raw.get("in_channels", 16)),
            patch_size=int(raw.get("all_patch_size", [2])[0]),
            f_patch_size=int(raw.get("all_f_patch_size", [1])[0]),
            dim=int(raw.get("dim", 3840)),
            n_layers=int(raw.get("n_layers", 30)),
            n_refiner_layers=int(raw.get("n_refiner_layers", 2)),
            n_heads=int(raw.get("n_heads", 30)),
            n_kv_heads=int(raw.get("n_kv_heads", 30)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            qk_norm=bool(raw.get("qk_norm", True)),
            cap_feat_dim=int(raw.get("cap_feat_dim", 2560)),
            rope_theta=float(raw.get("rope_theta", 256.0)),
            t_scale=float(raw.get("t_scale", 1000.0)),
            axes_dims=tuple(int(x) for x in raw.get("axes_dims", (32, 48, 48))),
            axes_lens=tuple(int(x) for x in raw.get("axes_lens", (1536, 512, 512))),
            shift=shift,
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


def _apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply complex interleaved RoPE matching view_as_real(view_as_complex(x) * polar(1, theta)).

    x: [B, S, H, D], cos/sin: [B, S, 1, D // 2] in FP32.
    """
    x_f32 = x.to(torch.float32)
    x0 = x_f32[..., 0::2]
    x1 = x_f32[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2).to(x.dtype)


class _TimestepEmbedder(nn.Module):
    def __init__(self, out_size: int = ADALN_EMBED_DIM, mid_size: int = 1024, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, mid_size, bias=True),
            nn.SiLU(),
            nn.Linear(mid_size, out_size, bias=True),
        )
        half = freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.to(torch.float32).unsqueeze(-1) * self.freqs.unsqueeze(0)
        # diffusers ZImage TimestepEmbedder concatenates [cos, sin] (cos first).
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _ZImageAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, *, qk_norm: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.norm_q = _RMSNorm(self.head_dim, eps=eps) if qk_norm else None
        self.norm_k = _RMSNorm(self.head_dim, eps=eps) if qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.to_q(x).view(b, s, self.n_heads, self.head_dim)
        k = self.to_k(x).view(b, s, self.n_heads, self.head_dim)
        v = self.to_v(x).view(b, s, self.n_heads, self.head_dim)
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)
        q = _apply_interleaved_rope(q, cos, sin).transpose(1, 2)
        k = _apply_interleaved_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        return self.to_out[0](out)


class _ZImageFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _ZImageBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, *, norm_eps: float, qk_norm: bool, modulation: bool) -> None:
        super().__init__()
        self.modulation = modulation
        self.attention = _ZImageAttention(dim, n_heads, qk_norm=qk_norm, eps=norm_eps)
        self.feed_forward = _ZImageFeedForward(dim, int(dim / 3 * 8))
        self.attention_norm1 = _RMSNorm(dim, eps=norm_eps)
        self.attention_norm2 = _RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = _RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = _RMSNorm(dim, eps=norm_eps)
        if modulation:
            self.adaLN_modulation = nn.Sequential(nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        adaln_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modulation:
            mod = self.adaLN_modulation(adaln_input).unsqueeze(1)
            scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
            scale_msa = 1.0 + scale_msa
            scale_mlp = 1.0 + scale_mlp
            gate_msa = torch.tanh(gate_msa)
            gate_mlp = torch.tanh(gate_mlp)
            attn_out = self.attention(self.attention_norm1(x) * scale_msa, cos, sin, attn_mask=attn_mask)
            x = x + gate_msa * self.attention_norm2(attn_out)
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        else:
            attn_out = self.attention(self.attention_norm1(x), cos, sin, attn_mask=attn_mask)
            x = x + self.attention_norm2(attn_out)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class _FinalLayer(nn.Module):
    def __init__(self, dim: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(dim, ADALN_EMBED_DIM), dim, bias=True),
        )

    def forward(self, x: torch.Tensor, adaln_input: torch.Tensor) -> torch.Tensor:
        scale = (1.0 + self.adaLN_modulation(adaln_input)).unsqueeze(1)
        return self.linear(self.norm_final(x) * scale)


def patchify_latents(latents: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Patchify [B, C, H_lat, W_lat] -> [B, (H_lat/p)*(W_lat/p), p*p*C]."""
    b, c, h, w = latents.shape
    h_t, w_t = h // patch_size, w // patch_size
    return (
        latents.view(b, c, h_t, patch_size, w_t, patch_size)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(b, h_t * w_t, patch_size * patch_size * c)
    )


def unpatchify_latents(
    patches: torch.Tensor,
    height_lat: int,
    width_lat: int,
    *,
    channels: int = 16,
    patch_size: int = 2,
) -> torch.Tensor:
    """Unpatchify [B, (H_lat/p)*(W_lat/p), p*p*C] -> [B, C, H_lat, W_lat]."""
    b = patches.shape[0]
    h_t, w_t = height_lat // patch_size, width_lat // patch_size
    return (
        patches[:, : h_t * w_t, :]
        .view(b, h_t, w_t, patch_size, patch_size, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(b, channels, height_lat, width_lat)
    )


def flow_match_euler_sigmas(
    step_index: torch.Tensor,
    step_count: torch.Tensor,
    *,
    shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form shifted FlowMatchEulerDiscreteScheduler (sigma_k, sigma_next) in FP32."""
    k = step_index.to(torch.float32)
    n = step_count.to(torch.float32).clamp_min(1.0)
    s_k = ((n - k) / n).clamp(0.0, 1.0)
    s_next = ((n - k - 1.0) / n).clamp(0.0, 1.0)
    sigma_k = (shift * s_k) / (1.0 + (shift - 1.0) * s_k)
    sigma_next = (shift * s_next) / (1.0 + (shift - 1.0) * s_next)
    return sigma_k, sigma_next


class ZImageTransformer(nn.Module):
    """ZImageTransformer2DModel split cleanly into caption refiner and denoiser stages."""

    def __init__(self, config: ZImageTransformerConfig) -> None:
        super().__init__()
        if config.n_kv_heads != config.n_heads:
            raise ValueError(
                f"ZImageTransformer requires n_kv_heads == n_heads; got {config.n_kv_heads} vs {config.n_heads}"
            )
        self.config = config
        self.t_embedder = _TimestepEmbedder(out_size=min(config.dim, ADALN_EMBED_DIM), mid_size=1024, freq_dim=256)
        self.cap_embedder = nn.Sequential(
            _RMSNorm(config.cap_feat_dim, eps=config.norm_eps),
            nn.Linear(config.cap_feat_dim, config.dim, bias=True),
        )
        self.cap_pad_token = nn.Parameter(torch.zeros((1, config.dim)))
        self.x_pad_token = nn.Parameter(torch.zeros((1, config.dim)))

        patch_key = f"{config.patch_size}-{config.f_patch_size}"
        self.all_x_embedder = nn.ModuleDict({patch_key: nn.Linear(config.patch_dim, config.dim, bias=True)})
        self.all_final_layer = nn.ModuleDict({patch_key: _FinalLayer(config.dim, config.patch_dim)})
        self._patch_key = patch_key

        self.context_refiner = nn.ModuleList([
            _ZImageBlock(config.dim, config.n_heads, norm_eps=config.norm_eps, qk_norm=config.qk_norm, modulation=False)
            for _ in range(config.n_refiner_layers)
        ])
        self.noise_refiner = nn.ModuleList([
            _ZImageBlock(config.dim, config.n_heads, norm_eps=config.norm_eps, qk_norm=config.qk_norm, modulation=True)
            for _ in range(config.n_refiner_layers)
        ])
        self.layers = nn.ModuleList([
            _ZImageBlock(config.dim, config.n_heads, norm_eps=config.norm_eps, qk_norm=config.qk_norm, modulation=True)
            for _ in range(config.n_layers)
        ])

        # Precompute 3D RoPE cos/sin tables in FP64 -> FP32 matching RopeEmbedder exactly.
        for axis, (d, end) in enumerate(zip(config.axes_dims, config.axes_lens)):
            freqs = 1.0 / (config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
            pos = torch.arange(end, dtype=torch.float64)
            angles = torch.outer(pos, freqs).to(torch.float32)
            self.register_buffer(f"rope_cos_{axis}", torch.cos(angles), persistent=False)
            self.register_buffer(f"rope_sin_{axis}", torch.sin(angles), persistent=False)

    def _caption_rope(self, batch: int, max_cap_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Caption token j in 0..max_cap_len-1 has (t=1+j, h=0, w=0).
        idx_t = torch.arange(1, max_cap_len + 1, device=self.rope_cos_0.device, dtype=torch.long).clamp(
            0, self.config.axes_lens[0] - 1
        )
        cos_t = self.rope_cos_0[idx_t]
        sin_t = self.rope_sin_0[idx_t]
        cos_h = self.rope_cos_1[0:1].expand(max_cap_len, -1)
        sin_h = self.rope_sin_1[0:1].expand(max_cap_len, -1)
        cos_w = self.rope_cos_2[0:1].expand(max_cap_len, -1)
        sin_w = self.rope_sin_2[0:1].expand(max_cap_len, -1)
        cos = torch.cat((cos_t, cos_h, cos_w), dim=-1)[None, :, None, :].expand(batch, -1, -1, -1)
        sin = torch.cat((sin_t, sin_h, sin_w), dim=-1)[None, :, None, :].expand(batch, -1, -1, -1)
        return cos, sin

    def _image_rope(
        self,
        cap_len: torch.Tensor,
        image_width: torch.Tensor,
        patch_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Image patch idx in 0..patch_tokens-1 has (t=cap_len+1, h=idx//W_t, w=idx%W_t).
        b = cap_len.shape[0]
        device = cap_len.device
        stride_px = 8 * self.config.patch_size  # 16 px per patch token
        w_t = (image_width.to(torch.long) // stride_px).clamp_min(1)  # [B]
        p_idx = torch.arange(patch_tokens, device=device, dtype=torch.long).unsqueeze(0)  # [1, P]
        h_idx = torch.div(p_idx, w_t.unsqueeze(1), rounding_mode="floor").clamp(0, self.config.axes_lens[1] - 1)
        w_idx = torch.remainder(p_idx, w_t.unsqueeze(1)).clamp(0, self.config.axes_lens[2] - 1)
        t_idx = (cap_len.to(torch.long) + 1).clamp(0, self.config.axes_lens[0] - 1)  # [B]

        cos_t = self.rope_cos_0[t_idx].unsqueeze(1).expand(b, patch_tokens, -1)
        sin_t = self.rope_sin_0[t_idx].unsqueeze(1).expand(b, patch_tokens, -1)
        cos_h = self.rope_cos_1[h_idx]
        sin_h = self.rope_sin_1[h_idx]
        cos_w = self.rope_cos_2[w_idx]
        sin_w = self.rope_sin_2[w_idx]
        cos = torch.cat((cos_t, cos_h, cos_w), dim=-1).unsqueeze(2)
        sin = torch.cat((sin_t, sin_h, sin_w), dim=-1).unsqueeze(2)
        return cos, sin

    def encode_caption(
        self,
        cap_feat: torch.Tensor,
        query_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run timestep-independent cap_embedder + SEQ_MULTI_OF=32 padding + context_refiner.

        Returns (cap_refined [B, max_cap_len, dim], cap_len [B] int32).
        """
        b, max_cap_len, _ = cap_feat.shape
        device = cap_feat.device
        orig_len = query_lengths.to(torch.int64).clamp(min=1, max=max_cap_len)
        cap_len = (((orig_len + (SEQ_MULTI_OF - 1)) // SEQ_MULTI_OF) * SEQ_MULTI_OF).clamp(max=max_cap_len)

        cap = self.cap_embedder(cap_feat.to(self.cap_embedder[0].weight.dtype))
        pos = torch.arange(max_cap_len, device=device, dtype=torch.int64).unsqueeze(0)
        is_pad_slot = (pos >= orig_len.unsqueeze(1)) & (pos < cap_len.unsqueeze(1))
        is_active = pos < cap_len.unsqueeze(1)

        pad_tok = self.cap_pad_token.to(cap.dtype).unsqueeze(0)
        cap = torch.where(is_pad_slot.unsqueeze(-1), pad_tok, cap)
        cap = torch.where(is_active.unsqueeze(-1), cap, torch.zeros_like(cap))

        # Bidirectional attention among active 0..cap_len-1 tokens; masked slots attend only to self to avoid NaN.
        eye = torch.eye(max_cap_len, device=device, dtype=torch.bool).unsqueeze(0)
        mask = is_active.unsqueeze(1) | eye  # [B, S, S]
        attn_mask = torch.where(mask.unsqueeze(1), 0.0, float("-inf")).to(cap.dtype)

        cos, sin = self._caption_rope(b, max_cap_len)
        for layer in self.context_refiner:
            cap = layer(cap, cos, sin, attn_mask=attn_mask)
        cap = torch.where(is_active.unsqueeze(-1), cap, torch.zeros_like(cap))
        return cap, cap_len.to(torch.int32)

    def predict_patch_velocity(
        self,
        x_patches: torch.Tensor,
        cap_refined: torch.Tensor,
        cap_len: torch.Tensor,
        t_norm: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """Predict raw transformer patch output [B, P, 64] for t_norm = 1.0 - sigma.

        Note: official ZImagePipeline negates this output (noise_pred = -out) before Euler stepping.
        """
        b, patch_tokens, _ = x_patches.shape
        max_cap_len = cap_refined.shape[1]
        device = x_patches.device
        dtype = self.all_x_embedder[self._patch_key].weight.dtype

        adaln_input = self.t_embedder(t_norm * self.config.t_scale).to(dtype)
        x = self.all_x_embedder[self._patch_key](x_patches.to(dtype))

        x_cos, x_sin = self._image_rope(cap_len, image_width, patch_tokens)
        for layer in self.noise_refiner:
            x = layer(x, x_cos, x_sin, attn_mask=None, adaln_input=adaln_input)

        cap_cos, cap_sin = self._caption_rope(b, max_cap_len)
        unified = torch.cat((x, cap_refined.to(dtype)), dim=1)
        uni_cos = torch.cat((x_cos, cap_cos), dim=1)
        uni_sin = torch.cat((x_sin, cap_sin), dim=1)

        # Mask out unused trailing caption slots [cap_len .. max_cap_len).
        cap_pos = torch.arange(max_cap_len, device=device, dtype=torch.int64).unsqueeze(0)
        cap_valid = cap_pos < cap_len.to(torch.int64).unsqueeze(1)
        x_valid = torch.ones((b, patch_tokens), device=device, dtype=torch.bool)
        key_valid = torch.cat((x_valid, cap_valid), dim=1)  # [B, P + max_cap_len]
        attn_mask = torch.where(key_valid[:, None, None, :], 0.0, float("-inf")).to(dtype)
        attn_mask = attn_mask.expand(b, 1, unified.shape[1], unified.shape[1])

        for layer in self.layers:
            unified = layer(unified, uni_cos, uni_sin, attn_mask=attn_mask, adaln_input=adaln_input)

        return self.all_final_layer[self._patch_key](unified[:, :patch_tokens, :], adaln_input)

    def denoise_step(
        self,
        x_patches_f32: torch.Tensor,
        cap_refined: torch.Tensor,
        cap_len: torch.Tensor,
        step_index: torch.Tensor,
        step_count: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """Run one FlowMatch Euler denoising step in patchified FP32 latent space."""
        sigma_k, sigma_next = flow_match_euler_sigmas(step_index, step_count, shift=self.config.shift)
        t_norm = 1.0 - sigma_k
        model_out = self.predict_patch_velocity(x_patches_f32, cap_refined, cap_len, t_norm, image_width)
        # noise_pred = -model_out; x_{k+1} = x_k + (sigma_next - sigma_k) * noise_pred
        #                                  = x_k + (sigma_k - sigma_next) * model_out
        dt = (sigma_k - sigma_next).view(-1, 1, 1)
        return x_patches_f32 + dt * model_out.to(torch.float32)


def load_z_image_transformer(
    snapshot_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
) -> ZImageTransformer:
    """Load ZImageTransformer2DModel weights directly from sharded safetensors."""
    transformer_dir = snapshot_dir / "transformer"
    scheduler_cfg = snapshot_dir / "scheduler" / "scheduler_config.json"
    config = ZImageTransformerConfig.from_files(transformer_dir / "config.json", scheduler_cfg)
    with torch.device("meta"):
        model = ZImageTransformer(config)

    index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for key, shard_name in weight_map.items():
        by_shard.setdefault(shard_name, []).append(key)

    state_dict: dict[str, torch.Tensor] = {}
    for shard_name, keys in sorted(by_shard.items()):
        with safe_open(transformer_dir / shard_name, framework="pt", device="cpu") as f:
            for key in keys:
                state_dict[key] = f.get_tensor(key).to(dtype=dtype)

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"ZImageTransformer weight mismatch: missing={missing}, unexpected={unexpected}")

    # Materialize non-persistent FP32 sinusoidal/RoPE buffers cleanly before moving to device.
    half = model.t_embedder.freq_dim // 2
    model.t_embedder.freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
    for axis, (d, end) in enumerate(zip(config.axes_dims, config.axes_lens)):
        freqs = 1.0 / (config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        pos = torch.arange(end, dtype=torch.float64)
        angles = torch.outer(pos, freqs).to(torch.float32)
        setattr(model, f"rope_cos_{axis}", torch.cos(angles))
        setattr(model, f"rope_sin_{axis}", torch.sin(angles))

    return model.to(device=device).eval()
