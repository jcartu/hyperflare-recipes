# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-KV Flare v0.7.4 diffusion recipe declaration for Tongyi-MAI/Z-Image-Turbo."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

# Pure-Python layout constants shared with bootstrap.py so recipe declarations
# import cleanly without torch or safetensors.
MAX_PROMPT_TOKENS = 512
TRANSFORMER_DIM = 3840
LATENT_CHANNELS = 16
PATCH_SIZE = 2
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS  # 64
MAX_PATCH_TOKENS = 4096  # covers 1024x1024 (4096), 1280x768 (3840), 768x1280 (3840)

# Per-request STATE_ROWS byte layout (all offsets 256-byte aligned).
LATENT_OFFSET = 0
LATENT_BYTES = MAX_PATCH_TOKENS * PATCH_DIM * 4  # 1,048,576 bytes (FP32)
CAP_OFFSET = LATENT_OFFSET + LATENT_BYTES
CAP_BYTES = MAX_PROMPT_TOKENS * TRANSFORMER_DIM * 2  # 3,932,160 bytes (BF16)
CAP_LEN_OFFSET = CAP_OFFSET + CAP_BYTES
CAP_LEN_BYTES = 256  # int32 at offset 0
STATE_ROW_BYTES = CAP_LEN_OFFSET + CAP_LEN_BYTES  # 4,980,992 bytes (~4.75 MiB)


@dataclass(frozen=True)
class ZImageTurboParameters(RecipeParameters):
    """Preparation parameters for Z-Image-Turbo."""


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Z-Image-Turbo preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="z_image_turbo",
    served_model_name="Z-Image-Turbo",
    prepare=prepare,
    usage=usage,
    # Text SamplingDefaults do not apply to image diffusion recipes.
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="z-image-turbo",
            repository="Tongyi-MAI/Z-Image-Turbo",
            revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            architecture="ZImagePipeline",
            stored_bytes=32_835_000_000,
            device_bytes=20_500_000_000,
        ),
    ),
    context=MAX_PROMPT_TOKENS,
    page_tokens=0,
    parameters=ZImageTurboParameters(
        tensor_parallel=1,
        max_concurrency=2,
        max_concurrency_limit=8,
        compiled_forwards=False,
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: RankCosts(
            state_row_bytes=STATE_ROW_BYTES,
            page_bytes=0,
            graph_bytes=4 << 30,
        ),
    }),
)
