# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable single-frame pure-2D AutoencoderKLQwenImage21 RGBA VAE decoder.

Single-frame pure-2D reduction of ``diffusers.AutoencoderKLQwenImage21.decode`` for
single images (``T = 1, first_chunk = True``):
- ``QwenImage21CausalConv3d`` operates on 4D ``[O, I, kH, kW]`` weights via ``Conv2d``.
- ``QwenImage21Resample`` ``time_conv`` is never invoked on frame 0 (``feat_cache[idx] is None``).
- ``QwenImage21DupUp3D`` with ``first_chunk=True`` slices the terminal temporal slot
  ``factor_t - 1``, reducing to pure 2D channel-repeat + 2x pixel-shuffle.
- ``QwenImage21RMS_norm`` uses FP32 ``F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma``.
- Outputs 4-channel ``uint8 [B, H, W, 4]`` (``IMAGE_RGBA_U8``), supporting native
  transparent PNG/WebP and RGBX JPEG in Flare v0.7.4.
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


@dataclass(frozen=True)
class QwenImage21VaeConfig:
    base_dim: int = 96
    decoder_base_dim: int = 144
    z_dim: int = 64
    dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8)
    num_res_blocks: int = 2
    temperal_downsample: tuple[bool, ...] = (False, True, True, True)
    in_channels: int = 4
    out_channels: int = 4
    is_residual: bool = True
    scale_factor_spatial: int = 16
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    @classmethod
    def from_file(cls, path: Path) -> QwenImage21VaeConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            base_dim=int(raw.get("base_dim", 96)),
            decoder_base_dim=int(raw.get("decoder_base_dim") or raw.get("base_dim", 96)),
            z_dim=int(raw.get("z_dim", 64)),
            dim_mult=tuple(int(v) for v in raw.get("dim_mult", (1, 2, 4, 8, 8))),
            num_res_blocks=int(raw.get("num_res_blocks", 2)),
            temperal_downsample=tuple(bool(v) for v in raw.get("temperal_downsample", (False, True, True, True))),
            in_channels=int(raw.get("in_channels", 4)),
            out_channels=int(raw.get("out_channels", 4)),
            is_residual=bool(raw.get("is_residual", True)),
            scale_factor_spatial=int(raw.get("scale_factor_spatial", 16)),
            latents_mean=tuple(float(v) for v in raw.get("latents_mean", ())),
            latents_std=tuple(float(v) for v in raw.get("latents_std", ())),
        )


class _WanRMSNorm2d(nn.Module):
    """Exact 2D specialization of ``QwenImage21RMS_norm`` (channel-first FP32 L2 norm)."""

    def __init__(self, dim: int, *, shape_4d: bool = True) -> None:
        super().__init__()
        self.scale = math.sqrt(dim)
        # Match safetensors shapes: [C, 1, 1, 1] in resnets/norm_out, [C, 1, 1] in attention.
        gamma_shape = (dim, 1, 1, 1) if shape_4d else (dim, 1, 1)
        self.gamma = nn.Parameter(torch.ones(gamma_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        normed = F.normalize(x.to(torch.float32), dim=1).to(x.dtype)
        gamma = self.gamma.view(1, -1, 1, 1)
        return normed * self.scale * gamma


class _DupUp2d(nn.Module):
    """Exact single-frame (T=1, first_chunk=True) equivalent of ``QwenImage21DupUp3D``."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 2) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.factor_t = int(factor_t)
        self.factor_s = int(factor_s)
        factor = self.factor_t * self.factor_s * self.factor_s
        if (self.out_channels * factor) % self.in_channels != 0:
            raise ValueError(
                f"out_channels * factor ({self.out_channels * factor}) not divisible by in_channels ({self.in_channels})"
            )
        self.repeats = (self.out_channels * factor) // self.in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, in_c, H, W]
        b, _, h, w = x.shape
        y = x.repeat_interleave(self.repeats, dim=1)
        y = y.view(b, self.out_channels, self.factor_t, self.factor_s, self.factor_s, h, w)
        # first_chunk=True slices [:, :, factor_t - 1:] -> single frame at index factor_t - 1
        y = y[:, :, self.factor_t - 1]
        y = y.permute(0, 1, 4, 2, 5, 3).contiguous()
        return y.view(b, self.out_channels, h * self.factor_s, w * self.factor_s)


class _ResidualBlock2d(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm1 = _WanRMSNorm2d(in_dim, shape_4d=True)
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1)
        self.norm2 = _WanRMSNorm2d(out_dim, shape_4d=True)
        self.conv2 = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        y = self.conv1(F.silu(self.norm1(x)))
        y = self.conv2(F.silu(self.norm2(y)))
        return y + h


class _AttentionBlock2d(nn.Module):
    """Single-head spatial self-attention matching ``QwenImage21AttentionBlock``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = _WanRMSNorm2d(dim, shape_4d=False)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x)
        qkv = self.to_qkv(y).view(b, 1, c * 3, h * w).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
        return self.proj(out) + x


class _MidBlock2d(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([_ResidualBlock2d(dim, dim), _ResidualBlock2d(dim, dim)])
        self.attentions = nn.ModuleList([_AttentionBlock2d(dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class _ResampleUp2d(nn.Module):
    """Single-frame 2x spatial upsampler (nearest-exact + 3x3 conv; time_conv unused on T=1)."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.resample = nn.Sequential(
            nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
            nn.Conv2d(dim, out_dim, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match QwenImage21Upsample: run nearest-exact in float32 then cast back.
        y = F.interpolate(x.to(torch.float32), scale_factor=(2.0, 2.0), mode="nearest-exact").to(x.dtype)
        return self.resample[1](y)


class _ResidualUpBlock2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        *,
        temperal_upsample: bool,
        up_flag: bool,
    ) -> None:
        super().__init__()
        self.avg_shortcut = (
            _DupUp2d(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2)
            if up_flag
            else None
        )
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(_ResidualBlock2d(cur, out_dim))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsampler = _ResampleUp2d(out_dim, out_dim) if up_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.avg_shortcut(x) if self.avg_shortcut is not None else None
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if shortcut is not None:
            x = x + shortcut
        return x


class _Decoder2d(nn.Module):
    def __init__(self, config: QwenImage21VaeConfig) -> None:
        super().__init__()
        dims = [config.decoder_base_dim * u for u in (config.dim_mult[-1], *config.dim_mult[::-1])]
        temperal_upsample = config.temperal_downsample[::-1]
        self.conv_in = nn.Conv2d(config.z_dim, dims[0], kernel_size=3, padding=1)
        self.mid_block = _MidBlock2d(dims[0])
        blocks = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            up_flag = i != len(config.dim_mult) - 1
            blocks.append(
                _ResidualUpBlock2d(
                    in_dim,
                    out_dim,
                    config.num_res_blocks,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                )
            )
        self.up_blocks = nn.ModuleList(blocks)
        self.norm_out = _WanRMSNorm2d(dims[-1], shape_4d=True)
        self.conv_out = nn.Conv2d(dims[-1], config.out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return x


class QwenImage21VaeDecoder(nn.Module):
    """Single-frame 64-channel latent -> 4-channel RGBA uint8 VAE decoder."""

    def __init__(self, config: QwenImage21VaeConfig) -> None:
        super().__init__()
        self.config = config
        self.post_quant_conv = nn.Conv2d(config.z_dim, config.z_dim, kernel_size=1)
        self.decoder = _Decoder2d(config)
        mean = (
            torch.tensor(config.latents_mean, dtype=torch.float32)
            if config.latents_mean
            else torch.zeros((config.z_dim,), dtype=torch.float32)
        )
        std = (
            torch.tensor(config.latents_std, dtype=torch.float32)
            if config.latents_std
            else torch.ones((config.z_dim,), dtype=torch.float32)
        )
        self.register_buffer("latents_mean", mean.view(1, config.z_dim, 1, 1), persistent=False)
        self.register_buffer("latents_std", std.view(1, config.z_dim, 1, 1), persistent=False)

    def decode_raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized ``[B, 64, H_lat, W_lat]`` latents to clamped ``[-1, 1]`` RGBA."""
        dtype = self.post_quant_conv.weight.dtype
        z = latents.to(torch.float32) * self.latents_std + self.latents_mean
        x = self.post_quant_conv(z.to(dtype))
        out = self.decoder(x)
        return torch.clamp(out, min=-1.0, max=1.0)

    def decode_to_rgba_u8(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized ``[B, 64, H_lat, W_lat]`` latents to ``uint8 [B, H, W, 4]``."""
        img = self.decode_raw(latents).to(torch.float32)
        img = (img * 0.5 + 0.5).clamp(0.0, 1.0)
        # Match diffusers VaeImageProcessor.numpy_to_pil: round(img * 255).astype(uint8)
        u8 = (img * 255.0).round().to(torch.uint8)
        return u8.permute(0, 2, 3, 1).contiguous()


def load_qwen_image21_vae_decoder(
    vae_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
) -> QwenImage21VaeDecoder:
    """Load AutoencoderKLQwenImage21 decoder weights directly from safetensors."""
    config = QwenImage21VaeConfig.from_file(vae_dir / "config.json")
    with torch.device("meta"):
        model = QwenImage21VaeDecoder(config)
        model = model.to(dtype=dtype)
    model = model.to_empty(device=device)

    if not config.latents_mean or len(config.latents_mean) != config.z_dim:
        raise ValueError(
            f"vae/config.json must provide latents_mean of length {config.z_dim}, "
            f"got {len(config.latents_mean)}"
        )
    if not config.latents_std or len(config.latents_std) != config.z_dim:
        raise ValueError(
            f"vae/config.json must provide latents_std of length {config.z_dim}, "
            f"got {len(config.latents_std)}"
        )
    mean = torch.tensor(config.latents_mean, device=device, dtype=torch.float32)
    std = torch.tensor(config.latents_std, device=device, dtype=torch.float32)
    model.latents_mean = mean.view(1, config.z_dim, 1, 1)
    model.latents_std = std.view(1, config.z_dim, 1, 1)

    params = dict(model.named_parameters())
    loaded: set[str] = set()
    with safe_open(str(vae_dir / "diffusion_pytorch_model.safetensors"), framework="pt", device=str(device)) as handle:
        for key in handle.keys():
            if key not in params:
                continue
            tensor = handle.get_tensor(key)
            params[key].data.copy_(tensor.to(dtype=dtype))
            loaded.add(key)

    missing = sorted(set(params.keys()) - loaded)
    if missing:
        raise RuntimeError(f"Missing QwenImage21 VAE decoder weights ({len(missing)}): {missing[:8]}")

    model.eval()
    return model
