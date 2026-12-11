# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone FluxTransformer2DModel and FlowMatch Euler step for FLUX.1-schnell."""

from __future__ import annotations

import math
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from .config import FluxTransformerConfig


def pack_latents(
    latents: torch.Tensor,
    *,
    channels: int = 16,
) -> torch.Tensor:
    """Pack VAE latents [B, C, H_lat, W_lat] into 2x2 patch tokens [B, (H_lat/2)*(W_lat/2), C*4]."""
    b, c, h_lat, w_lat = latents.shape
    if c != channels or h_lat % 2 != 0 or w_lat % 2 != 0:
        raise ValueError(f"Expected [B, {channels}, even, even], got {tuple(latents.shape)}")
    return (
        latents.view(b, c, h_lat // 2, 2, w_lat // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, (h_lat // 2) * (w_lat // 2), c * 4)
    )


def unpack_latents(
    patches: torch.Tensor,
    h_lat: int,
    w_lat: int,
    *,
    channels: int = 16,
) -> torch.Tensor:
    """Unpack patch tokens [B, (H_lat/2)*(W_lat/2), C*4] back to [B, C, H_lat, W_lat]."""
    b = int(patches.shape[0])
    h_t = h_lat // 2
    w_t = w_lat // 2
    return (
        patches.view(b, h_t, w_t, channels, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(b, channels, h_lat, w_lat)
    )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    return (x.to(torch.float32) * torch.rsqrt(var + eps)).to(x.dtype) * weight


def _layer_norm_no_affine(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=eps)


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply real interleaved Flux RoPE to x [B, S, H, D] with cos/sin [S, D] in FP32."""
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(dim=-1)
    x_rot = torch.stack((-x_imag, x_real), dim=-1).flatten(-2)
    c = cos.unsqueeze(0).unsqueeze(2)
    s = sin.unsqueeze(0).unsqueeze(2)
    return (x.to(torch.float32) * c + x_rot.to(torch.float32) * s).to(x.dtype)


class _RMSNormWeight(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class _TimestepMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, out_dim, bias=True)
        self.linear_2 = nn.Linear(out_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _CombinedTimestepTextEmbed(nn.Module):
    """Sinusoidal timestep embedding (cos-first, dim=256) + CLIP pooled text embedding."""

    def __init__(self, embedding_dim: int, pooled_projection_dim: int) -> None:
        super().__init__()
        self.timestep_embedder = _TimestepMLP(256, embedding_dim)
        self.text_embedder = _TimestepMLP(pooled_projection_dim, embedding_dim)
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("time_freqs", freqs, persistent=False)

    def forward(self, timestep_scaled: torch.Tensor, pooled_projections: torch.Tensor) -> torch.Tensor:
        args = timestep_scaled.to(torch.float32).unsqueeze(-1) * self.time_freqs.unsqueeze(0)
        t_proj = torch.cat((torch.cos(args), torch.sin(args)), dim=-1).to(dtype=pooled_projections.dtype)
        return self.timestep_embedder(t_proj) + self.text_embedder(pooled_projections)


class _FluxAdaLayerNormZero(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 6 * dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.linear(F.silu(temb)).chunk(6, dim=-1)
        x = _layer_norm_no_affine(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class _FluxAdaLayerNormZeroSingle(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 3 * dim, bias=True)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift_msa, scale_msa, gate_msa = self.linear(F.silu(temb)).chunk(3, dim=-1)
        x = _layer_norm_no_affine(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        return x, gate_msa


class _FluxAdaLayerNormContinuous(nn.Module):
    """Final AdaLN: note scale FIRST, shift SECOND (matches diffusers AdaLayerNormContinuous)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 2 * dim, bias=True)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(temb).to(x.dtype)).chunk(2, dim=-1)
        return _layer_norm_no_affine(x) * (1.0 + scale).unsqueeze(1) + shift.unsqueeze(1)


class _FluxGeluProj(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class _FluxFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.ModuleList(
            [
                _FluxGeluProj(dim, hidden_dim),
                nn.Identity(),
                nn.Linear(hidden_dim, dim, bias=True),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](x))


class _FluxJointAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.norm_q = _RMSNormWeight(head_dim, eps=1e-6)
        self.norm_k = _RMSNormWeight(head_dim, eps=1e-6)

        self.add_q_proj = nn.Linear(dim, dim, bias=True)
        self.add_k_proj = nn.Linear(dim, dim, bias=True)
        self.add_v_proj = nn.Linear(dim, dim, bias=True)
        self.norm_added_q = _RMSNormWeight(head_dim, eps=1e-6)
        self.norm_added_k = _RMSNormWeight(head_dim, eps=1e-6)

        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True)])
        self.to_add_out = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, s_img, d = hidden_states.shape
        s_txt = int(encoder_hidden_states.shape[1])

        q = self.norm_q(self.to_q(hidden_states).view(b, s_img, self.num_heads, self.head_dim))
        k = self.norm_k(self.to_k(hidden_states).view(b, s_img, self.num_heads, self.head_dim))
        v = self.to_v(hidden_states).view(b, s_img, self.num_heads, self.head_dim)

        eq = self.norm_added_q(self.add_q_proj(encoder_hidden_states).view(b, s_txt, self.num_heads, self.head_dim))
        ek = self.norm_added_k(self.add_k_proj(encoder_hidden_states).view(b, s_txt, self.num_heads, self.head_dim))
        ev = self.add_v_proj(encoder_hidden_states).view(b, s_txt, self.num_heads, self.head_dim)

        # Flux joint sequence order is [text, image].
        q = _apply_rotary_emb(torch.cat((eq, q), dim=1), rotary_cos, rotary_sin).transpose(1, 2)
        k = _apply_rotary_emb(torch.cat((ek, k), dim=1), rotary_cos, rotary_sin).transpose(1, 2)
        v = torch.cat((ev, v), dim=1).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, s_txt + s_img, d)
        enc_out = self.to_add_out(attn[:, :s_txt, :])
        img_out = self.to_out[0](attn[:, s_txt:, :])
        return img_out, enc_out


class _FluxDoubleBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.norm1 = _FluxAdaLayerNormZero(dim)
        self.norm1_context = _FluxAdaLayerNormZero(dim)
        self.attn = _FluxJointAttention(dim, num_heads, head_dim)
        self.ff = _FluxFeedForward(dim, mlp_dim)
        self.ff_context = _FluxFeedForward(dim, mlp_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_img, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, temb)
        norm_txt, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(encoder_hidden_states, temb)

        img_attn, txt_attn = self.attn(norm_img, norm_txt, rotary_cos, rotary_sin)
        hidden_states = hidden_states + gate_msa.unsqueeze(1) * img_attn
        norm_img_ff = _layer_norm_no_affine(hidden_states) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * self.ff(norm_img_ff)

        encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * txt_attn
        norm_txt_ff = (
            _layer_norm_no_affine(encoder_hidden_states) * (1.0 + c_scale_mlp.unsqueeze(1))
            + c_shift_mlp.unsqueeze(1)
        )
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * self.ff_context(norm_txt_ff)
        return encoder_hidden_states, hidden_states


class _FluxSingleAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.norm_q = _RMSNormWeight(head_dim, eps=1e-6)
        self.norm_k = _RMSNormWeight(head_dim, eps=1e-6)

    def forward(self, x: torch.Tensor, rotary_cos: torch.Tensor, rotary_sin: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = self.norm_q(self.to_q(x).view(b, s, self.num_heads, self.head_dim))
        k = self.norm_k(self.to_k(x).view(b, s, self.num_heads, self.head_dim))
        v = self.to_v(x).view(b, s, self.num_heads, self.head_dim)
        q = _apply_rotary_emb(q, rotary_cos, rotary_sin).transpose(1, 2)
        k = _apply_rotary_emb(k, rotary_cos, rotary_sin).transpose(1, 2)
        v = v.transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, s, d)


class _FluxSingleBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.norm = _FluxAdaLayerNormZeroSingle(dim)
        self.attn = _FluxSingleAttention(dim, num_heads, head_dim)
        self.proj_mlp = nn.Linear(dim, mlp_dim, bias=True)
        self.proj_out = nn.Linear(dim + mlp_dim, dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
    ) -> torch.Tensor:
        norm_x, gate = self.norm(hidden_states, temb)
        mlp_h = F.gelu(self.proj_mlp(norm_x), approximate="tanh")
        attn_h = self.attn(norm_x, rotary_cos, rotary_sin)
        return hidden_states + gate.unsqueeze(1) * self.proj_out(torch.cat((attn_h, mlp_h), dim=-1))


class FluxTransformer2D(nn.Module):
    """Exact FluxTransformer2DModel (FLUX.1-schnell, guidance_embeds=False)."""

    def __init__(self, config: FluxTransformerConfig, *, max_axis_len: int = 256) -> None:
        super().__init__()
        self.config = config
        dim = config.inner_dim
        self.x_embedder = nn.Linear(config.in_channels, dim, bias=True)
        self.context_embedder = nn.Linear(config.joint_attention_dim, dim, bias=True)
        self.time_text_embed = _CombinedTimestepTextEmbed(dim, config.pooled_projection_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                _FluxDoubleBlock(dim, config.num_attention_heads, config.attention_head_dim, config.mlp_ratio)
                for _ in range(config.num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                _FluxSingleBlock(dim, config.num_attention_heads, config.attention_head_dim, config.mlp_ratio)
                for _ in range(config.num_single_layers)
            ]
        )
        self.norm_out = _FluxAdaLayerNormContinuous(dim)
        self.proj_out = nn.Linear(dim, config.out_channels, bias=True)

        self._max_axis_len = int(max_axis_len)
        self._init_rope_tables()

    def _init_rope_tables(self, *, device: torch.device | str | None = None) -> None:
        """Build non-persistent 1D FP64 -> FP32 RoPE tables for axes (16, 56, 56)."""
        build_dev = "cpu" if device is not None else None
        pos = torch.arange(self._max_axis_len, dtype=torch.float64, device=build_dev)
        for axis_idx, axis_dim in enumerate(self.config.axes_dims_rope):
            freqs = 1.0 / (
                self.config.rope_theta
                ** (torch.arange(0, axis_dim, 2, dtype=torch.float64, device=build_dev) / axis_dim)
            )
            angles = torch.outer(pos, freqs)
            cos_tab = angles.cos().repeat_interleave(2, dim=-1).to(dtype=torch.float32)
            sin_tab = angles.sin().repeat_interleave(2, dim=-1).to(dtype=torch.float32)
            if device is not None:
                cos_tab = cos_tab.to(device=device)
                sin_tab = sin_tab.to(device=device)
            self.register_buffer(f"rope_cos_{axis_idx}", cos_tab, persistent=False)
            self.register_buffer(f"rope_sin_{axis_idx}", sin_tab, persistent=False)

    def _build_rotary_emb(
        self,
        text_len: int,
        patch_tokens: int,
        image_width: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # txt_ids = zeros(text_len, 3); img_ids = (0, row, col) with w_t = image_width // 16.
        w_t = torch.div(image_width.reshape(-1)[0].to(torch.int64), 16, rounding_mode="floor").clamp(min=1)
        idx = torch.arange(patch_tokens, device=device, dtype=torch.int64)
        row = torch.div(idx, w_t, rounding_mode="floor")
        col = idx - row * w_t
        row = row.clamp(0, int(self.rope_cos_1.shape[0]) - 1)
        col = col.clamp(0, int(self.rope_cos_2.shape[0]) - 1)

        zeros_txt = torch.zeros(text_len, device=device, dtype=torch.int64)
        zeros_img = torch.zeros(patch_tokens, device=device, dtype=torch.int64)
        a0_idx = torch.cat((zeros_txt, zeros_img), dim=0)
        a1_idx = torch.cat((zeros_txt, row), dim=0)
        a2_idx = torch.cat((zeros_txt, col), dim=0)

        cos = torch.cat(
            (self.rope_cos_0[a0_idx], self.rope_cos_1[a1_idx], self.rope_cos_2[a2_idx]),
            dim=-1,
        )
        sin = torch.cat(
            (self.rope_sin_0[a0_idx], self.rope_sin_1[a1_idx], self.rope_sin_2[a2_idx]),
            dim=-1,
        )
        return cos, sin

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """Predict FlowMatch velocity for packed latents [B, S_img, 64] at normalized timestep in [0, 1]."""
        s_txt = int(encoder_hidden_states.shape[1])
        s_img = int(hidden_states.shape[1])
        rotary_cos, rotary_sin = self._build_rotary_emb(s_txt, s_img, image_width, hidden_states.device)

        h = self.x_embedder(hidden_states)
        enc = self.context_embedder(encoder_hidden_states)
        temb = self.time_text_embed(timestep.to(h.dtype) * 1000.0, pooled_projections)

        for block in self.transformer_blocks:
            enc, h = block(h, enc, temb, rotary_cos, rotary_sin)

        joint = torch.cat((enc, h), dim=1)
        for block in self.single_transformer_blocks:
            joint = block(joint, temb, rotary_cos, rotary_sin)

        h = joint[:, s_txt:, :]
        h = self.norm_out(h, temb)
        return self.proj_out(h)

    def denoise_step(
        self,
        latents_f32: torch.Tensor,
        t5_embeds: torch.Tensor,
        clip_pool: torch.Tensor,
        step_index: torch.Tensor,
        step_count: torch.Tensor,
        image_width: torch.Tensor,
    ) -> torch.Tensor:
        """Execute one FlowMatch Euler step for FLUX.1-schnell (shift=1.0, no dynamic shifting)."""
        k = step_index.reshape(-1).to(torch.float32)
        n = step_count.reshape(-1).to(torch.float32).clamp(min=1.0)
        sigma_k = (n - k) / n
        sigma_next = (n - k - 1.0) / n

        model_dtype = self.x_embedder.weight.dtype
        model_out = self.forward(
            latents_f32.to(model_dtype),
            t5_embeds.to(model_dtype),
            clip_pool.to(model_dtype),
            sigma_k,
            image_width,
        )
        dt = (sigma_next - sigma_k).view(-1, 1, 1)
        return latents_f32.to(torch.float32) + dt * model_out.to(torch.float32)


def load_flux_transformer(
    transformer_dir: Path,
    *,
    device: torch.device | str | int,
    dtype: torch.dtype = torch.bfloat16,
) -> FluxTransformer2D:
    """Load FLUX.1-schnell transformer shards directly from safetensors with strict verification."""
    config = FluxTransformerConfig.from_file(transformer_dir / "config.json")
    target_device = torch.device(device)
    with torch.device("meta"):
        model = FluxTransformer2D(config)
    shard_paths = sorted(transformer_dir.glob("diffusion_pytorch_model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No transformer safetensors shards found under {transformer_dir}")
    state_dict: dict[str, torch.Tensor] = {}
    for shard in shard_paths:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                state_dict[key] = sf.get_tensor(key).to(device=target_device, dtype=dtype)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"FluxTransformer2D weight mismatch: missing={missing}, unexpected={unexpected}")
    # Materialize non-persistent FP32 frequency buffers directly on target_device.
    half = 128
    model.time_text_embed.time_freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=target_device) / half
    )
    model._init_rope_tables(device=target_device)
    return model.eval()
