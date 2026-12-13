# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel Qwen plans must leave room for a full token embedding per rank."""

from math import prod

import pytest

from ignition import planning
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import TEXT_PREFIX, expected_tensors
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE


@pytest.mark.parametrize("recipe,geometry", [(RECIPE, QWEN38_GEOMETRY), (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY)])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_minimum_kv_budget_preserves_replicated_embedding(recipe, geometry, world_size):
    checkpoint = recipe.checkpoints[0]
    dtype, shape = next(
        (dtype, shape) for name, dtype, shape in expected_tensors(geometry=geometry)
        if name == f"{TEXT_PREFIX}.embed_tokens.weight"
    )
    assert dtype == "BF16"
    embedding = prod(shape) * 2
    sharded = checkpoint.device_bytes + checkpoint.expansion_bytes - embedding
    router_padding = geometry.num_hidden_layers * 15 * geometry.hidden_size * 2
    rank_weights = embedding + router_padding + -(-sharded // world_size)

    def fit(free):
        gpus = tuple(planning.Gpu(i, "SM120", f"GPU-{i}", 96 << 30, free, (12, 0)) for i in range(world_size))
        return planning.fit(recipe, checkpoint, gpus, reserve_bytes=0)

    plan = fit(96 << 30)
    minimum = (rank_weights + plan.graph_bytes + plan.live_bytes + plan.headroom_bytes
               + plan.minimum_pages * plan.costs.page_bytes)
    assert not fit(minimum - 1).fits
    exact = fit(minimum)
    assert exact.fits and exact.pages == plan.minimum_pages
