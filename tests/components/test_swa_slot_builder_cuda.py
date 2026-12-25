# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA slot selection at signed limits, padded layouts and compiled graph replay."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder, build_swa_slots
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay
from tests.components.test_glm54_loop_ops_cuda import _reference_swa_slots


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)

_MAX = 2**63 - 1
_SENTINEL = -789


def _inputs():
    positions = torch.tensor(
        [_MAX, _MAX - 1, _MAX - 4, _MAX - 126, -(2**63), -1, 0, 65, 129, 7, 8],
        device="cuda", dtype=torch.int64,
    )
    requests = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, -1, 2], device="cuda", dtype=torch.int32)
    tables = torch.tensor(
        [[_SENTINEL, 7, 2, _SENTINEL, _SENTINEL], [_SENTINEL, 3, 5, _SENTINEL, _SENTINEL]],
        device="cuda", dtype=torch.int32,
    )
    return positions, requests, tables


@pytest.mark.parametrize("ring_capacity", [0, 128])
@pytest.mark.parametrize("width", [13, 16])
@torch.no_grad()
def test_extreme_positions_and_padded_rows(ring_capacity, width):
    positions, requests, table_storage = _inputs()
    tables = table_storage[:, 1:3]
    original_tables = table_storage.clone()
    config = dict(page_size=64, window_size=10, max_window=width, ring_capacity=ring_capacity)
    expected_indices, expected_lengths = _reference_swa_slots(positions, requests, tables, **config)
    storage = torch.full((positions.numel(), width + 7), _SENTINEL, device="cuda", dtype=torch.int32)
    indices = storage[:, 2:2 + width]
    lengths = torch.full_like(requests, _SENTINEL)
    slots, counts = build_swa_slots(
        positions, requests, tables, **config, extra_selected_indices=indices, extra_selected_lengths=lengths,
    )
    assert slots is indices and counts is lengths
    assert torch.equal(indices, expected_indices)
    assert torch.equal(lengths, expected_lengths)
    assert (storage[:, :2] == _SENTINEL).all() and (storage[:, 2 + width:] == _SENTINEL).all()
    assert torch.equal(table_storage, original_tables)


@torch.no_grad()
def test_invalid_calls_do_not_allocate_or_mutate_cuda_storage():
    positions, requests, table_storage = _inputs()
    tables = table_storage[:, 1:3]
    rows = positions.numel()
    indices = torch.full((rows, 16), _SENTINEL, dtype=torch.int32, device="cuda")
    lengths = torch.full_like(requests, _SENTINEL)
    operands = positions, requests, table_storage, indices, lengths
    snapshots = [operand.clone() for operand in operands]
    config = dict(page_size=64, window_size=10, max_window=16)
    overlapping_rows = indices.as_strided((rows, 16), (15, 1))
    overlapping_lengths = indices.view(-1)[1:rows + 1]
    bound = PreparedSwaSlotBuilder(**config, extra_selected_indices=indices, extra_selected_lengths=lengths)
    other_device = torch.device("cuda", positions.device.index + 1)
    unbound = PreparedSwaSlotBuilder(**config, device=other_device, warmup=False)

    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    with pytest.raises(ValueError, match="extra_selected_indices.*stride"):
        build_swa_slots(positions, requests, tables, **config, extra_selected_indices=overlapping_rows)
    with pytest.raises(ValueError, match="extra_selected_indices.*stride"):
        PreparedSwaSlotBuilder(**config, extra_selected_indices=overlapping_rows)
    with pytest.raises(ValueError, match="overlap"):
        PreparedSwaSlotBuilder(**config, extra_selected_indices=indices, extra_selected_lengths=overlapping_lengths)
    with pytest.raises(ValueError, match="overlap"):
        bound(positions, requests, tables, extra_selected_lengths=overlapping_lengths)
    with pytest.raises(ValueError, match="overlap"):
        build_swa_slots(positions, requests, indices[:, :2], **config, extra_selected_indices=indices)
    with pytest.raises(ValueError, match="overlap"):
        build_swa_slots(positions, requests, tables, **config, extra_selected_lengths=requests)
    with pytest.raises(ValueError, match="positions.*dtype"):
        bound(requests, requests, tables)
    with pytest.raises(ValueError, match="requests.*dtype"):
        bound(positions, positions, tables)
    with pytest.raises(ValueError, match="device"):
        unbound(positions, requests, tables)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    for operand, snapshot in zip(operands, snapshots, strict=True):
        assert torch.equal(operand, snapshot)


@torch.no_grad()
def test_compiled_builder_replays_changed_positions_without_allocations():
    positions, requests, table_storage = _inputs()
    tables = table_storage[:, 1:3]
    indices = torch.empty((positions.numel(), 16), device="cuda", dtype=torch.int32)
    lengths = torch.empty_like(requests)
    config = dict(page_size=64, window_size=10, max_window=16, ring_capacity=128)
    builder = PreparedSwaSlotBuilder(**config, extra_selected_indices=indices, extra_selected_lengths=lengths)

    def forward(p, r, table):
        return builder(p, r, table)

    compiled = torch.compile(forward, fullgraph=True, dynamic=False)
    expected = _reference_swa_slots(positions, requests, tables, **config)
    slots, counts = compiled(positions, requests, tables)
    assert torch.equal(slots, expected[0]) and torch.equal(counts, expected[1])
    replay_positions = positions.roll(2)
    replay_expected = _reference_swa_slots(replay_positions, requests, tables, **config)

    def reset():
        positions.copy_(replay_positions)
        indices.fill_(_SENTINEL)
        lengths.fill_(_SENTINEL)

    assert_cuda_graph_zero_alloc_replay(
        lambda: compiled(positions, requests, tables),
        outputs=(indices, lengths),
        reset=reset,
        check_determinism=True,
    )
    assert torch.equal(indices, replay_expected[0])
    assert torch.equal(lengths, replay_expected[1])


@torch.no_grad()
def test_physical_slot_int32_overflow_maps_to_invalid_and_bare_cuda_device():
    # page_id = 2**26 with page_size = 64 produces 2**32 which would wrap to 0 without an int32 bound;
    # page_id = (2**31 - 1) // 64 = 33_554_431 with offset 63 lands at exact INT32_MAX.
    page_size = 64
    max_valid_page = (2**31 - 1) // page_size
    positions = torch.tensor([63, 64 + 63], device="cuda", dtype=torch.int64)
    requests = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    tables = torch.tensor([[max_valid_page, 1 << 26]], device="cuda", dtype=torch.int32)
    builder = PreparedSwaSlotBuilder(page_size=page_size, window_size=4, max_window=16, device="cuda")
    slots, counts = builder(positions, requests, tables)
    assert counts.tolist() == [4, 4]
    assert slots[0, :4].tolist() == [max_valid_page * page_size + off for off in (60, 61, 62, 63)]
    assert slots[1, :4].tolist() == [-1, -1, -1, -1]
