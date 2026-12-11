# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-KV Flare v0.7.4 diffusion recipe declaration for Qwen/Qwen-Image-2.1-Turbo."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

# Keep recipe discovery free of torch/safetensors imports (constants validated in bootstrap.py).
MAX_PROMPT_TOKENS = 512
STATE_ROW_BYTES = 272_630_016  # 4 MiB latents + 256 MiB BF16 prefix KV + 256 B cap_len
QWEN_IMAGE21_REVISION = "fc13ba1986fcb905854dc8de2f52eee395f49b5b"


@dataclass(frozen=True)
class QwenImage21Parameters(RecipeParameters):
    """Preparation parameters for Qwen-Image-2.1-Turbo."""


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
        raise ValueError("Qwen-Image-2.1-Turbo preparation supports one local GPU")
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
    name="qwen_image21",
    served_model_name="Qwen-Image-2.1-Turbo",
    prepare=prepare,
    usage=usage,
    # Zero-KV diffusion recipe (vocabulary=0); uses the 8-step Turbo sample_sigmas from Qwen/Qwen-Image-2.1-Turbo@fc13ba19.
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="qwen-image-2.1-turbo",
            repository="Qwen/Qwen-Image-2.1-Turbo",
            revision=QWEN_IMAGE21_REVISION,
            architecture="QwenImage21Pipeline",
            stored_bytes=33_930_000_000,
            device_bytes=29_500_000_000,
        ),
    ),
    context=MAX_PROMPT_TOKENS,
    page_tokens=0,
    parameters=QwenImage21Parameters(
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
            # Reflects measured SM120 graph capture pool (~11,280 MiB).
            graph_bytes=12 << 30,
        ),
    }),
)
