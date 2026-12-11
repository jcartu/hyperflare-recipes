# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-KV Flare v0.7.4 diffusion recipe declaration for black-forest-labs/FLUX.1-schnell."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .config import MAX_PROMPT_TOKENS, STATE_ROW_BYTES


@dataclass(frozen=True)
class FluxSchnellParameters(RecipeParameters):
    """Preparation parameters for FLUX.1-schnell."""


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
        raise ValueError("FLUX.1-schnell preparation supports one local GPU")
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
    name="flux_schnell",
    served_model_name="FLUX.1-schnell",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="flux-schnell",
            repository="black-forest-labs/FLUX.1-schnell",
            revision="169573f54945f633efbe126a40a5676b4228363c",
            architecture="FluxPipeline",
            stored_bytes=33_720_000_000,
            device_bytes=33_720_000_000,
            expansion_bytes=280_000_000,
        ),
    ),
    context=MAX_PROMPT_TOKENS,
    page_tokens=0,
    parameters=FluxSchnellParameters(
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
