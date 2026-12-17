# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PromptScoring workspace propagation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs as pl
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight


class _FakeQuantizedWeight:
    out_features = 64


class _StubProjection:
    def __init__(self, calls: list[dict], source, weight, output, **kwargs):
        self.calls = calls
        calls.append(dict(source=source, weight=weight, output=output, kwargs=kwargs))

    def functional(self, *, session):
        return lambda x: x


class _StubReduction:
    def __init__(self, logits, targets, values, frame, **kwargs):
        self.kwargs = kwargs

    def functional(self, *, session):
        return lambda x: None


def test_prompt_scoring_allocate_and_prepare_threads_workspace_to_quantized_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        pl,
        "QuantizedProjection",
        lambda source, weight, output, **kw: _StubProjection(calls, source, weight, output, **kw),
    )
    monkeypatch.setattr(pl, "PreparedPromptReduction", _StubReduction)

    arena = object()
    override = object()
    buffers: dict[str, torch.Tensor] = {}
    config = SimpleNamespace(prompt_logprobs=True, prefill_chunk_size=pl.BLOCK_ROWS + 8)
    frame = torch.zeros(1, dtype=torch.int32)

    scoring = pl.PromptScoring.allocate(
        config, torch.device("cpu"), buffers, frame=frame, workspace=arena
    )
    assert scoring is not None
    assert scoring.workspace is arena
    assert set(buffers) == {"prompt_target_tokens", "prompt_logprobs"}

    source = torch.zeros((pl.BLOCK_ROWS + 8, 32), dtype=torch.bfloat16)
    weight = _FakeQuantizedWeight()
    scoring.prepare(
        source, weight, vocabulary=64, session=None, coordinator=None, name="prompt"
    )
    assert len(calls) == 2
    assert all(c["kwargs"]["activation_mode"] == "auto" for c in calls)
    assert all(c["kwargs"]["workspace"] is arena for c in calls)

    calls.clear()
    scoring.prepare(
        source,
        weight,
        vocabulary=64,
        session=None,
        coordinator=None,
        name="prompt",
        workspace=override,
    )
    assert len(calls) == 2
    assert all(c["kwargs"]["workspace"] is override for c in calls)

    scoring.close()
    assert scoring.workspace is None


def test_prompt_scoring_unquantized_and_tensor_fp8_do_not_receive_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unq_calls: list[dict] = []
    fp8_calls: list[dict] = []
    monkeypatch.setattr(
        pl,
        "UnquantizedProjection",
        lambda source, weight, output, **kw: _StubProjection(unq_calls, source, weight, output, **kw),
    )
    monkeypatch.setattr(pl, "PreparedPromptReduction", _StubReduction)
    import hyperflare_recipes.components.tensor_fp8 as tfp8

    monkeypatch.setattr(
        tfp8,
        "TensorFP8Projection",
        lambda source, weight, output, **kw: _StubProjection(fp8_calls, source, weight, output, **kw),
    )

    arena = object()
    frame = torch.zeros(1, dtype=torch.int32)
    scoring = pl.PromptScoring(16, torch.device("cpu"), frame=frame, workspace=arena)
    source = torch.zeros((16, 32), dtype=torch.bfloat16)

    bf16_weight = torch.zeros((64, 32), dtype=torch.bfloat16)
    scoring.prepare(source, bf16_weight, vocabulary=64, session=None, coordinator=None, name="bf16")
    assert len(unq_calls) == 1
    assert "workspace" not in unq_calls[0]["kwargs"]

    fp8_weight = TensorFP8Weight(
        packed=SimpleNamespace(in_features=32, out_features=64),
        input_scale=torch.ones((), dtype=torch.float32),
    )
    scoring.prepare(source, fp8_weight, vocabulary=64, session=None, coordinator=None, name="fp8")
    assert len(fp8_calls) == 1
    assert "workspace" not in fp8_calls[0]["kwargs"]


def test_prompt_scoring_allocate_disabled_returns_none_without_mutating_buffers() -> None:
    buffers: dict[str, torch.Tensor] = {}
    config = SimpleNamespace(prompt_logprobs=False, prefill_chunk_size=128)
    frame = torch.zeros(1, dtype=torch.int32)
    assert (
        pl.PromptScoring.allocate(
            config, torch.device("cpu"), buffers, frame=frame, workspace=object()
        )
        is None
    )
    assert buffers == {}
