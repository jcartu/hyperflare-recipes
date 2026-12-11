# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PreparedPagedAttention capacity and schedule wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention.paged.schedule import schedule_nbytes
from hyperflare_recipes.components import paged_attention
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_schedule import PreparedPagedSchedules


def _stub_paged_backend(monkeypatch, *, max_work_items: int, max_partial_rows: int):
    captured = {}
    capacity = SimpleNamespace(
        max_work_items=max_work_items,
        max_partial_rows=max_partial_rows,
    )
    fake_plan = SimpleNamespace(request=lambda **kwargs: kwargs)

    monkeypatch.setattr(paged_attention.paged, "decode_graph_capacity", lambda **kwargs: capacity)
    monkeypatch.setattr(paged_attention.paged, "verify_graph_capacity", lambda **kwargs: capacity)
    monkeypatch.setattr(paged_attention.paged, "extend_graph_capacity", lambda **kwargs: capacity)

    def record_plan(caps, *, invocation):
        captured["caps"] = caps
        captured["invocation"] = invocation
        return fake_plan

    monkeypatch.setattr(paged_attention.paged, "plan", record_plan)
    monkeypatch.setattr(paged_attention, "declare", lambda session, requests: None)
    monkeypatch.setattr(paged_attention, "register_finalizer", lambda session, fn, **kwargs: None)
    return captured


@pytest.mark.parametrize("mode", ["prefill", "extend"])
@pytest.mark.parametrize("msa", [False, True], ids=["dense", "msa"])
def test_extend_and_prefill_partial_row_budget_and_schedule_registration(monkeypatch, mode, msa):
    captured = _stub_paged_backend(monkeypatch, max_work_items=376, max_partial_rows=1089)
    rows, pages_per_req = 33, 33
    q = torch.zeros((rows, 16, 128), dtype=torch.bfloat16)
    key = torch.zeros((pages_per_req + 1, 128, 1, 128), dtype=torch.float8_e4m3fn)
    value = torch.zeros_like(key)
    pages = torch.zeros((1, pages_per_req), dtype=torch.int32)
    lengths = torch.tensor([4099], dtype=torch.int32)
    cu = torch.tensor([0, rows], dtype=torch.int32)
    output = torch.zeros_like(q)
    unit = torch.ones((1,), dtype=torch.float32)
    selected = torch.full((1, rows, 16), -1, dtype=torch.int32) if msa else None
    schedules = PreparedPagedSchedules(lengths, cu, 1)

    op = PreparedPagedAttention(
        q,
        key,
        value,
        pages,
        lengths,
        cu,
        output,
        k_descale=unit,
        v_descale=unit,
        selected_blocks=selected,
        mode=mode,
        width=1,
        session=None,
        workspace=None,
        name=f"attn.{mode}.{'msa' if msa else 'dense'}",
        schedules=schedules,
    )

    caps = captured["caps"]
    invocation = captured["invocation"]
    assert caps.mode == "extend"
    assert caps.max_total_q == rows
    assert caps.max_work_items == 376
    assert caps.max_partial_rows == (0 if msa else 1089)
    assert caps.msa_block_sparse is msa
    assert caps.msa_union_tile is msa
    assert "force_split_kv" not in invocation
    assert "query_len" not in invocation
    assert schedules.components == [op]
    assert op.schedule_storage is schedules.storage
    assert schedules.storage.shape == (1, schedule_nbytes(caps))


@pytest.mark.parametrize(
    "mode,width,rows,expect_registered",
    [
        ("verify", 6, 14, True),
        ("decode", 1, 2, False),
    ],
)
def test_msa_decode_and_verify_preserve_split_kv_budgets_and_schedule_gate(
    monkeypatch, mode, width, rows, expect_registered
):
    captured = _stub_paged_backend(monkeypatch, max_work_items=64, max_partial_rows=100)
    batch, pages_per_req = 2, 33
    q = torch.zeros((rows, 16, 128), dtype=torch.bfloat16)
    key = torch.zeros((pages_per_req + 1, 128, 1, 128), dtype=torch.float8_e4m3fn)
    value = torch.zeros_like(key)
    pages = torch.zeros((batch, pages_per_req), dtype=torch.int32)
    lengths = torch.full((batch,), 4099, dtype=torch.int32)
    cu = torch.tensor([0, width, batch * width], dtype=torch.int32)
    output = torch.zeros_like(q)
    unit = torch.ones((1,), dtype=torch.float32)
    selected = torch.full((1, rows, 16), -1, dtype=torch.int32)
    schedules = PreparedPagedSchedules(lengths, cu, 1)

    op = PreparedPagedAttention(
        q,
        key,
        value,
        pages,
        lengths,
        cu,
        output,
        k_descale=unit,
        v_descale=unit,
        selected_blocks=selected,
        mode=mode,
        width=width,
        session=None,
        workspace=None,
        name=f"attn.{mode}.msa",
        schedules=schedules,
    )

    caps = captured["caps"]
    invocation = captured["invocation"]
    schedule_rows = batch * width if mode == "verify" else rows
    assert caps.mode == mode
    assert caps.max_total_q == max(schedule_rows, rows)
    assert caps.max_work_items == max(64, schedule_rows * 32)
    assert caps.max_partial_rows == max(100, schedule_rows * 32)
    assert caps.msa_block_sparse is True
    assert caps.msa_union_tile is False
    assert invocation["force_split_kv"] is True
    if mode == "verify":
        assert invocation["query_len"] == width
    else:
        assert "query_len" not in invocation
    if expect_registered:
        assert schedules.components == [op]
        assert op.schedule_storage is schedules.storage
    else:
        assert schedules.components == []
        assert op.schedule_storage is None
