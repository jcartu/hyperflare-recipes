# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ring commit geometry, SM120 cache policy, and exact staged record transfers."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpretedFunction, interpreter_builder

from hyperflare_recipes.components import ring_commit


def _prepare(*, record=16, offsets=(8, 64), shape=(4, 115), strides=(128, 1), batch=2):
    device = torch.device("cuda:0")
    backing = torch.empty_strided(shape, strides, dtype=torch.uint8, device=device)
    rows = torch.empty(batch, dtype=torch.int64, device=device)
    workspace = torch.empty((len(offsets), batch, 10 * record), dtype=torch.uint8, device=device)
    return ring_commit.PreparedRingCommit(backing, offsets, rows, torch.empty_like(rows),
        token_capacity=5, window_tokens=3, record_bytes=record, staging=workspace)


def test_preparation_rejects_invalid_backing_and_overlapping_regions():
    with FakeTensorMode():
        for geometry in ({"shape": (0, 115)}, {"strides": (114, 1)}, {"strides": (256, 2)}):
            with pytest.raises(ValueError, match="backing"):
                _prepare(**geometry)
        for offsets in ((8, 8), (55, 8), (8, 68)):
            with pytest.raises(ValueError, match="ring regions"):
                _prepare(offsets=offsets)


def test_preparation_rejects_triton_grid_and_block_limits():
    with FakeTensorMode():
        device = torch.device("cuda:0")
        backing = torch.empty((4, 16), dtype=torch.uint8, device=device)
        rows = torch.empty(65536, dtype=torch.int64, device=device)
        with pytest.raises(ValueError, match="launch grid"):
            ring_commit.PreparedRingCommit(backing, (0,), rows, torch.empty_like(rows),
                token_capacity=1, window_tokens=1, record_bytes=8)
        rows_prod = torch.empty(32768, dtype=torch.int64, device=device)
        backing_prod = torch.empty((4, 65536 * 8), dtype=torch.uint8, device=device)
        with pytest.raises(ValueError, match="launch grid"):
            ring_commit.PreparedRingCommit(backing_prod, (0,), rows_prod, torch.empty_like(rows_prod),
                token_capacity=65536, window_tokens=65536, record_bytes=8)
        rows_small = torch.empty(1, dtype=torch.int64, device=device)
        huge_record = 8 * 1_048_576 + 8
        backing_huge = torch.empty((2, huge_record), dtype=torch.uint8, device=device)
        with pytest.raises(ValueError, match="block size"):
            ring_commit.PreparedRingCommit(backing_huge, (0,), rows_small, torch.empty_like(rows_small),
                token_capacity=1, window_tokens=1, record_bytes=huge_record)


@pytest.mark.parametrize("operand", ["counts", "rows", "starts", "staging"])
@pytest.mark.parametrize("mismatch", ["shape", "dtype", "device"])
def test_incompatible_operands_fail_before_launch(operand, mismatch):
    with FakeTensorMode():
        operation = _prepare()
        args = dict(counts=torch.empty_like(operation.rows, dtype=torch.int32), rows=operation.rows,
                    starts=operation.starts, staging=operation.staging)
        value = args[operand]
        if mismatch == "shape":
            args[operand] = value[:1]
        elif mismatch == "dtype":
            args[operand] = value.float() if operand == "counts" else value.int()
        else:
            args[operand] = torch.empty_like(value, device="cuda:1")
        if operand != "counts":
            with pytest.raises(ValueError):
                ring_commit.PreparedRingCommit(operation.backing, (8, 64), args["rows"], args["starts"],
                    token_capacity=5, window_tokens=3, record_bytes=16, staging=args["staging"])
        operation.functional()
        with pytest.raises(ValueError, match=operand):
            operation(**args)


def test_staging_rejects_noncontiguous_record_bytes():
    with FakeTensorMode():
        operation = _prepare()
        staging = torch.empty_strided(operation.staging_shape, (512, 256, 2), device="cuda:0", dtype=torch.uint8)
        with pytest.raises(ValueError, match="staging"):
            operation(torch.empty_like(operation.rows), staging=staging, rows=operation.rows, starts=operation.starts)


def test_fake_cuda_tracing_bypasses_physical_device_switch(monkeypatch):
    device = torch.device("cuda:0")
    fake_mode = FakeTensorMode()
    with fake_mode:
        backing = torch.empty_strided((4, 128), (128, 1), dtype=torch.uint8, device=device)
        rows = torch.empty(2, dtype=torch.int64, device=device)
        starts = torch.empty_like(rows)
        counts = torch.empty_like(rows, dtype=torch.int32)
        workspace = torch.empty((2, 2, 8 * 16), dtype=torch.uint8, device=device)
        operation = ring_commit.PreparedRingCommit(
            backing, (8, 64), rows, starts, token_capacity=5, window_tokens=3, record_bytes=16, staging=workspace
        ).functional()
        # Trace directly with torch.cuda.device intact under FakeTensorMode.
        operation(counts, staging=workspace, rows=rows, starts=starts)

    # Verify make_fx(..., tracing_mode="fake") records the Triton wrapper with torch.cuda.device intact.
    gm = make_fx(
        lambda c, s, r, st: operation(c, staging=s, rows=r, starts=st),
        tracing_mode="fake",
    )(counts, workspace, rows, starts)
    assert any("triton_kernel_wrapper" in str(node.target) for node in gm.graph.nodes)

    # Guard torch.cuda.device so even on a CUDA host no physical device switch occurs during fake tracing.
    def _forbid_device_switch(*args, **kwargs):
        raise AssertionError("torch.cuda.device must not be called during fake tracing")

    monkeypatch.setattr(torch.cuda, "device", _forbid_device_switch)
    with fake_mode:
        operation(counts, staging=workspace, rows=rows, starts=starts)
    gm_guarded = make_fx(
        lambda c, s, r, st: operation(c, staging=s, rows=r, starts=st),
        tracing_mode="fake",
    )(counts, workspace, rows, starts)
    assert any("triton_kernel_wrapper" in str(node.target) for node in gm_guarded.graph.nodes)


@pytest.mark.parametrize("record,block,use_u64", [(524, 1024, False), (528, 128, True)])
def test_sm120_evicts_staged_loads_and_backing_stores_first(record, block, use_u64):
    if isinstance(ring_commit._commit, InterpretedFunction):
        pytest.skip("PTX compilation requires the Triton JIT")
    signature = dict(Staged="*u8", Backing="*u8", Offsets="*i64", Rows="*i64", Starts="*i64", Lengths="*i32")
    constants = dict(ROW_STRIDE=256 * record, STAGED_STRIDE=136 * record, REGION_STRIDE=4 * 136 * record,
                     ROWS_STRIDE=2, STARTS_STRIDE=3, LENGTHS_STRIDE=2, MAX_ROWS=7, TOKEN_CAPACITY=8, WINDOW=128,
                     RECORD=record, BLOCK=block, USE_U64=use_u64)
    compiled = triton.compile(ASTSource(fn=ring_commit._commit, signature=signature, constexprs=constants),
                              target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    instructions = compiled.asm["ptx"].splitlines()
    for opcode in ("ld.global", "st.global"):
        for width in ((".b64", ".b8") if use_u64 else (".b8",)):
            assert any(opcode in line and width in line and "evict_first" in line for line in instructions), (opcode, width)


@pytest.mark.parametrize("record,staging_origin,backing_origin,copy_bytes", [
    pytest.param(24, 8, 8, 8, id="aligned"),
    pytest.param(24, 1, 8, 1, id="unaligned-staging"),
    pytest.param(24, 8, 1, 1, id="unaligned-backing"),
    pytest.param(13, 8, 8, 1, id="odd-record"),
])
@pytest.mark.parametrize("requests,count_dtype", [
    pytest.param([(2, 2, 2), (1, 2**32 + 1, 5), (3, 4, 0)], torch.int32, id="wrap-and-retain-suffix"),
    pytest.param([(5, 0, 1), (10, 1, 2), (0, 2, 3), (-1, 0, 4)], torch.int64, id="invalid-rows"),
    pytest.param([(1, -1, 1), (2, -4, 3)], torch.int32, id="negative-starts"),
    pytest.param([(1, 0, -1), (2, 1, -(2**63))], torch.int64, id="negative-counts"),
    pytest.param([(1, 1, 105), (2, 2**63 - 1, 3), (3, 0, 2**32 + 1), (4, 2, 2**63 - 1)],
                 torch.int64, id="clamp-and-int64"),
])
def test_interpreted_request_major_commit_matches_sequential_writes(
        monkeypatch, record, staging_origin, backing_origin, copy_bytes, requests, count_dtype):
    window, capacity, max_rows = 3, 5, 5
    batch = len(requests)
    offsets = (7 * record, 2 * record)
    # Surround the logical rows and request slices with addressable sentinels.
    storage = torch.full((max_rows + 7, 12 * record + 16), 0xA5, dtype=torch.uint8)
    backing = storage[1:1 + max_rows, backing_origin:backing_origin + 12 * record]
    width = (window + capacity) * record
    workspace = torch.full((batch + 1, len(offsets), width + 104 * record), 0xCC, dtype=torch.uint8)
    staging = workspace[:batch, :, staging_origin:staging_origin + width].transpose(0, 1)
    staging.copy_(torch.arange(staging.numel()).remainder(251).byte().view_as(staging))
    expected = storage.clone()
    for request, (row, start, count) in enumerate(requests):
        if not 0 < row < max_rows or start < 0:
            continue
        for region, offset in enumerate(offsets):
            for token in range(min(count, capacity)):
                src = (window + token) * record
                dst = backing_origin + offset + (start + token) % window * record
                expected[row + 1, dst:dst + record] = staging[region, request, src:src + record]

    # CPU word accesses can succeed even when a CUDA word access would be misaligned.
    store = interpreter_builder.create_masked_store

    def check_store(ptrs, value, *args):
        assert value.data.itemsize == copy_bytes
        return store(ptrs, value, *args)

    with FakeTensorMode():
        operation = _prepare(record=record, offsets=offsets, shape=backing.shape, strides=backing.stride(),
                             batch=batch).functional()
    operation.backing, operation.offsets = backing, torch.tensor(offsets)
    monkeypatch.setattr(ring_commit, "_commit", InterpretedFunction(ring_commit._commit.fn))
    monkeypatch.setattr(interpreter_builder, "create_masked_store", check_store)
    rows, starts, counts = torch.tensor(requests, dtype=torch.int64).unbind(1)
    operation(counts.to(count_dtype), staging=staging, rows=rows, starts=starts)
    assert torch.equal(storage, expected)
