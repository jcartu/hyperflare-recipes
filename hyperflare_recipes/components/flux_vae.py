# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone 16-channel Flux AutoencoderKL decoder for Flare diffusion cores."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class FluxVaeConfig:
    """Configuration for the 16-channel Flux AutoencoderKL decoder."""

    latent_channels: int = 16
    out_channels: int = 3
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32
    norm_eps: float = 1e-6
    scaling_factor: float = 0.3611
    shift_factor: float = 0.1159
    use_post_quant_conv: bool = False

    @classmethod
    def from_file(cls, path: Path) -> FluxVaeConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            latent_channels=int(raw.get("latent_channels", 16)),
            out_channels=int(raw.get("out_channels", 3)),
            block_out_channels=tuple(int(x) for x in raw.get("block_out_channels", (128, 256, 512, 512))),
            layers_per_block=int(raw.get("layers_per_block", 2)),
            norm_num_groups=int(raw.get("norm_num_groups", 32)),
            norm_eps=float(raw.get("norm_eps", 1e-6)),
            scaling_factor=float(raw.get("scaling_factor", 0.3611)),
            shift_factor=float(raw.get("shift_factor", 0.1159)),
            use_post_quant_conv=bool(raw.get("use_post_quant_conv", False)),
        )


class _ResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, groups: int, eps: float) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        residual = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return residual + h


class _MidAttention2D(nn.Module):
    def __init__(self, channels: int, *, groups: int, eps: float) -> None:
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, channels, eps=eps, affine=True)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.group_norm(x).view(b, c, h * w).transpose(1, 2)
        q = self.to_q(normed).unsqueeze(1)
        k = self.to_k(normed).unsqueeze(1)
        v = self.to_v(normed).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        out = self.to_out[0](out).transpose(1, 2).reshape(b, c, h, w)
        return x + out


class _Upsample2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _UpDecoderBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_layers: int,
        add_upsample: bool,
        groups: int,
        eps: float,
    ) -> None:
        super().__init__()
        resnets = []
        for idx in range(num_layers):
            res_in = in_channels if idx == 0 else out_channels
            resnets.append(_ResnetBlock2D(res_in, out_channels, groups=groups, eps=eps))
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([_Upsample2D(out_channels)]) if add_upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x)
        return x


class _MidBlock2D(nn.Module):
    def __init__(self, channels: int, *, groups: int, eps: float) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([
            _ResnetBlock2D(channels, channels, groups=groups, eps=eps),
            _ResnetBlock2D(channels, channels, groups=groups, eps=eps),
        ])
        self.attentions = nn.ModuleList([_MidAttention2D(channels, groups=groups, eps=eps)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class FluxVaeDecoder(nn.Module):
    """Flux-compatible AutoencoderKL decoder converting [B, C, H/8, W/8] latents to RGB uint8."""

    def __init__(self, config: FluxVaeConfig) -> None:
        super().__init__()
        self.config = config
        reversed_channels = tuple(reversed(config.block_out_channels))
        top_ch = reversed_channels[0]
        self.conv_in = nn.Conv2d(config.latent_channels, top_ch, kernel_size=3, stride=1, padding=1)
        self.mid_block = _MidBlock2D(top_ch, groups=config.norm_num_groups, eps=config.norm_eps)

        up_blocks = []
        prev_ch = top_ch
        for idx, out_ch in enumerate(reversed_channels):
            is_final = idx == len(reversed_channels) - 1
            up_blocks.append(
                _UpDecoderBlock2D(
                    prev_ch,
                    out_ch,
                    num_layers=config.layers_per_block + 1,
                    add_upsample=not is_final,
                    groups=config.norm_num_groups,
                    eps=config.norm_eps,
                )
            )
            prev_ch = out_ch
        self.up_blocks = nn.ModuleList(up_blocks)
        self.conv_norm_out = nn.GroupNorm(
            config.norm_num_groups, config.block_out_channels[0], eps=config.norm_eps, affine=True
        )
        self.conv_out = nn.Conv2d(config.block_out_channels[0], config.out_channels, kernel_size=3, stride=1, padding=1)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled diffusion latents [B, 16, H/8, W/8] to [-1, 1] RGB tensor [B, 3, H, W]."""
        weight_dtype = self.conv_in.weight.dtype
        z = (latents.to(torch.float32) / self.config.scaling_factor + self.config.shift_factor).to(weight_dtype)
        h = self.conv_in(z)
        h = self.mid_block(h)
        for block in self.up_blocks:
            h = block(h)
        h = self.conv_out(F.silu(self.conv_norm_out(h)))
        return h

    def decode_to_rgb_u8(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents [B, 16, H/8, W/8] to contiguous uint8 [B, H, W, 3]."""
        rgb = self.decode(latents).to(torch.float32)
        rgb = ((rgb.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return rgb.permute(0, 2, 3, 1).contiguous()


def load_flux_vae_decoder(
    vae_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.float32,
) -> FluxVaeDecoder:
    """Load Flux AutoencoderKL decoder weights directly from safetensors."""
    config = FluxVaeConfig.from_file(vae_dir / "config.json")
    if config.use_post_quant_conv:
        raise ValueError("FluxVaeDecoder currently requires use_post_quant_conv=False")
    model = FluxVaeDecoder(config)
    weights_path = vae_dir / "diffusion_pytorch_model.safetensors"
    state_dict: dict[str, torch.Tensor] = {}
    with safe_open(weights_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("decoder."):
                state_dict[key[len("decoder."):]] = f.get_tensor(key)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ValueError(f"FluxVaeDecoder weight mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(dtype=dtype).to(device=device).eval()
