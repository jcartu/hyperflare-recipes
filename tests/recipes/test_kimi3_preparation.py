# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 and K3.1 preparation preserve explicit vision capacity."""

import importlib
from dataclasses import replace

import pytest


@pytest.fixture(params=("kimi3",))
def recipe_modules(request, monkeypatch):
    import torch

    def no_cuda(*args, **kwargs):
        pytest.fail("preparation configuration tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", no_cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bootstrap = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.bootstrap")
    recipe = importlib.import_module(f"hyperflare_recipes.recipes.{request.param}.recipe").RECIPE
    return bootstrap, recipe


def _make_parameters(bootstrap, *, max_active=4, vision=True, image_concurrency=None):
    defaults = bootstrap._default_parameters()
    vision_params = replace(
        defaults.vision,
        language_model_only=not vision,
        image_concurrency=image_concurrency,
    )
    return replace(defaults, max_concurrency=max_active, vision=vision_params)


def test_text_only_has_no_image_slots(recipe_modules):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=None)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.image_concurrency == 0 and not config.vision


@pytest.mark.parametrize("capacity", [0, 1, -1, False, 0.0])
def test_text_only_rejects_image_capacity(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, vision=False, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))


@pytest.mark.parametrize("active,capacity,expected", [(1, None, 1), (4, None, 4), (4, 1, 1)])
def test_vision_keeps_its_default_and_explicit_capacity(recipe_modules, active, capacity, expected):
    from ignition.parameters import ParameterContext

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=active, image_concurrency=capacity)
    params.validate(ParameterContext(recipe=recipe, root=params))
    config = bootstrap.PreparationConfig(parameters=params)
    assert config.vision and config.image_concurrency == expected


@pytest.mark.parametrize("capacity", [0, 5, -1, False, 0.0])
def test_vision_rejects_capacity_outside_active_requests(recipe_modules, capacity):
    from ignition.parameters import ParameterContext, UsageError

    bootstrap, recipe = recipe_modules
    params = _make_parameters(bootstrap, max_active=4, image_concurrency=capacity)
    with pytest.raises(UsageError, match="image-concurrency"):
        params.validate(ParameterContext(recipe=recipe, root=params))
