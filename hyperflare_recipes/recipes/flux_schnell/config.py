# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Snapshot configuration dataclasses for black-forest-labs/FLUX.1-schnell."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ClipTextConfig:
    """Configuration for openai/clip-vit-large-patch14 text encoder."""

    vocab_size: int = 49408
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    max_position_embeddings: int = 77
    layer_norm_eps: float = 1e-5
    hidden_act: str = "quick_gelu"
    bos_token_id: int = 49406
    eos_token_id: int = 49407

    @classmethod
    def from_file(cls, path: Path) -> ClipTextConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        act = str(raw.get("hidden_act", "quick_gelu"))
        if act != "quick_gelu":
            raise ValueError(f"ClipTextEncoder requires hidden_act=quick_gelu, got {act!r}")
        return cls(
            vocab_size=int(raw.get("vocab_size", 49408)),
            hidden_size=int(raw.get("hidden_size", 768)),
            intermediate_size=int(raw.get("intermediate_size", 3072)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 12)),
            num_attention_heads=int(raw.get("num_attention_heads", 12)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 77)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-5)),
            hidden_act=act,
        )


@dataclass(frozen=True)
class T5EncoderConfig:
    """Configuration for google/t5-v1_1-xxl encoder."""

    vocab_size: int = 32128
    d_model: int = 4096
    d_kv: int = 64
    d_ff: int = 10240
    num_layers: int = 24
    num_heads: int = 64
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    layer_norm_epsilon: float = 1e-6
    eos_token_id: int = 1
    pad_token_id: int = 0
    max_sequence_length: int = 256

    @classmethod
    def from_file(cls, path: Path, *, max_sequence_length: int = 256) -> T5EncoderConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not bool(raw.get("is_gated_act", True)):
            raise ValueError("T5TextEncoder requires is_gated_act=True (T5 v1.1 gated-gelu)")
        act = str(raw.get("dense_act_fn", "gelu_new"))
        if act != "gelu_new":
            raise ValueError(f"T5TextEncoder requires dense_act_fn=gelu_new, got {act!r}")
        return cls(
            vocab_size=int(raw.get("vocab_size", 32128)),
            d_model=int(raw.get("d_model", 4096)),
            d_kv=int(raw.get("d_kv", 64)),
            d_ff=int(raw.get("d_ff", 10240)),
            num_layers=int(raw.get("num_layers", 24)),
            num_heads=int(raw.get("num_heads", 64)),
            relative_attention_num_buckets=int(raw.get("relative_attention_num_buckets", 32)),
            relative_attention_max_distance=int(raw.get("relative_attention_max_distance", 128)),
            layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-6)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 0)),
            max_sequence_length=max_sequence_length,
        )


@dataclass(frozen=True)
class FluxTransformerConfig:
    """Configuration for FluxTransformer2DModel (FLUX.1-schnell, guidance_embeds=False)."""

    in_channels: int = 64
    out_channels: int = 64
    num_layers: int = 19
    num_single_layers: int = 38
    attention_head_dim: int = 128
    num_attention_heads: int = 24
    joint_attention_dim: int = 4096
    pooled_projection_dim: int = 768
    patch_size: int = 1
    guidance_embeds: bool = False
    axes_dims_rope: tuple[int, int, int] = (16, 56, 56)
    rope_theta: float = 10000.0
    mlp_ratio: float = 4.0

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_file(cls, path: Path) -> FluxTransformerConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        guidance_embeds = bool(raw.get("guidance_embeds", False))
        if guidance_embeds:
            raise ValueError("FLUX.1-schnell recipe requires guidance_embeds=False")
        patch_size = int(raw.get("patch_size", 1))
        if patch_size != 1:
            raise ValueError(f"FluxTransformer2D requires patch_size=1, got {patch_size}")
        axes = tuple(int(x) for x in raw.get("axes_dims_rope", (16, 56, 56)))
        if len(axes) != 3:
            raise ValueError(f"axes_dims_rope must have 3 entries, got {axes}")
        in_channels = int(raw.get("in_channels", 64))
        out_channels = int(raw.get("out_channels") or in_channels)
        return cls(
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=int(raw.get("num_layers", 19)),
            num_single_layers=int(raw.get("num_single_layers", 38)),
            attention_head_dim=int(raw.get("attention_head_dim", 128)),
            num_attention_heads=int(raw.get("num_attention_heads", 24)),
            joint_attention_dim=int(raw.get("joint_attention_dim", 4096)),
            pooled_projection_dim=int(raw.get("pooled_projection_dim", 768)),
            patch_size=patch_size,
            guidance_embeds=guidance_embeds,
            axes_dims_rope=(axes[0], axes[1], axes[2]),
        )


@dataclass(frozen=True)
class FluxSchnellSchedulerConfig:
    """Validated FlowMatchEulerDiscreteScheduler contract for FLUX.1-schnell."""

    num_train_timesteps: int = 1000
    shift: float = 1.0
    use_dynamic_shifting: bool = False

    @classmethod
    def from_file(cls, path: Path) -> FluxSchnellSchedulerConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        shift = float(raw.get("shift", 1.0))
        use_dynamic = bool(raw.get("use_dynamic_shifting", False))
        if use_dynamic or shift != 1.0:
            raise ValueError(
                f"FLUX.1-schnell scheduler requires shift=1.0 and use_dynamic_shifting=False, "
                f"got shift={shift}, use_dynamic_shifting={use_dynamic}"
            )
        return cls(
            num_train_timesteps=int(raw.get("num_train_timesteps", 1000)),
            shift=shift,
            use_dynamic_shifting=use_dynamic,
        )

MAX_PROMPT_TOKENS = 256
T5_HIDDEN_SIZE = 4096
CLIP_POOLED_DIM = 768
LATENT_CHANNELS = 16
PATCH_SIZE = 2
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS  # 64
MAX_PATCH_TOKENS = 4096  # covers 1024x1024 (4096), 1280x768 (3840), 768x1280 (3840)

# Per-request STATE_ROWS byte layout (all offsets 256-byte aligned).
LATENT_OFFSET = 0
LATENT_BYTES = MAX_PATCH_TOKENS * PATCH_DIM * 4  # 1,048,576 bytes (FP32)
T5_EMB_OFFSET = LATENT_OFFSET + LATENT_BYTES
T5_EMB_BYTES = MAX_PROMPT_TOKENS * T5_HIDDEN_SIZE * 2  # 2,097,152 bytes (BF16)
CLIP_POOL_OFFSET = T5_EMB_OFFSET + T5_EMB_BYTES
CLIP_POOL_BYTES = CLIP_POOLED_DIM * 2  # 1,536 bytes (BF16, multiple of 256)
STATE_ROW_BYTES = CLIP_POOL_OFFSET + CLIP_POOL_BYTES  # 3,147,264 bytes (~3.00 MiB)

# (width, height, default_variant)
DEFAULT_RESOLUTIONS: tuple[tuple[int, int, bool], ...] = (
    (1024, 1024, True),
    (1280, 768, False),
    (768, 1280, False),
)

DEFAULT_STEPS = 4
MIN_STEPS = 1
MAX_STEPS = 8
