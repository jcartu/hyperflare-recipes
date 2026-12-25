# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts, fake tracing and offline compilation for sliding-window slot selection."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import swa_slot_builder as swa
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder, build_swa_slots


_CONFIG = dict(page_size=64, window_size=10, max_window=16)
_LIMIT = tl.core.TRITON_MAX_TENSOR_NUMEL


def _inputs(tokens=3, device="cuda:0"):
    return (
        torch.empty(tokens, dtype=torch.int64, device=device),
        torch.empty(tokens, dtype=torch.int32, device=device),
        torch.empty_strided((2, 2), (5, 1), dtype=torch.int32, device=device),
    )


@pytest.fixture
def fake_inputs():
    with FakeTensorMode():
        yield _inputs()


def _forbid_empty(*args, **kwargs):
    raise AssertionError("invalid operands must fail before default output allocation")


def _forbid_alloc(monkeypatch):
    monkeypatch.setattr(torch, "empty", _forbid_empty)
    monkeypatch.setattr(torch.Tensor, "new_empty", _forbid_empty)


@pytest.mark.parametrize(
    "name,value",
    [
        ("page_size", False), ("page_size", 0), ("page_size", 1.0), ("page_size", 2**31),
        ("window_size", True), ("window_size", -1), ("window_size", 2**31),
        ("max_window", True), ("max_window", 0), ("max_window", 9), ("max_window", 2**31),
        ("ring_capacity", False), ("ring_capacity", -1), ("ring_capacity", 9),
        ("ring_capacity", 128.0), ("ring_capacity", 2**31),
    ],
)
def test_invalid_sizes_precede_allocation_and_warmup(fake_inputs, monkeypatch, name, value):
    config = {**_CONFIG, name: value}
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(*fake_inputs, **config)
    with pytest.raises(ValueError, match=name):
        PreparedSwaSlotBuilder(**config, device="cuda:0")


@pytest.mark.parametrize("source", ["window_size", "max_window", "indices"])
def test_oversized_block_precedes_allocation(fake_inputs, monkeypatch, source):
    config = dict(page_size=64, window_size=10)
    if source == "indices":
        config["extra_selected_indices"] = torch.empty((3, _LIMIT + 1), device="cuda:0", dtype=torch.int32)
    else:
        config[source] = _LIMIT + 1
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="TRITON_MAX_TENSOR_NUMEL"):
        build_swa_slots(*fake_inputs, **config)
    with pytest.raises(ValueError, match="TRITON_MAX_TENSOR_NUMEL"):
        PreparedSwaSlotBuilder(**config, device="cuda:0")


def test_largest_block_and_signed_scalar_arguments(fake_inputs):
    positions, requests, tables = fake_inputs
    # Bare "cuda" device normalizes to an explicit ordinal without initializing CUDA.
    was_initialized = torch.cuda.is_initialized()
    expected_device = torch.device("cuda", torch.cuda.current_device() if was_initialized else 0)
    builder = PreparedSwaSlotBuilder(
        page_size=2**31 - 1, window_size=_LIMIT, ring_capacity=2**31 - 1,
        positions_dtype=torch.int32, requests_dtype=torch.int64, device="cuda",
    )
    assert torch.cuda.is_initialized() == was_initialized
    assert builder.device == expected_device
    if expected_device == positions.device:
        indices, lengths = builder(requests, positions, tables)
        assert indices.shape == (3, _LIMIT) and lengths.shape == (3,)
        assert indices.dtype == lengths.dtype == torch.int32


def test_bare_cuda_device_preserves_nonzero_gpu_before_lazy_init(monkeypatch):
    # Live warmup=True with uninitialized CUDA must resolve bare "cuda" via current_device()
    # after validation (respecting set_device / torch.cuda.device) instead of hardcoding cuda:0.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    calls = []

    def fake_current_device():
        calls.append("current_device")
        return 2

    warmed = []
    monkeypatch.setattr(torch.cuda, "current_device", fake_current_device)
    monkeypatch.setattr(PreparedSwaSlotBuilder, "_warmup", lambda self: warmed.append(self.device))

    builder_warm = PreparedSwaSlotBuilder(**_CONFIG, device="cuda", warmup=True)
    assert calls == ["current_device"]
    assert builder_warm.device == torch.device("cuda", 2)
    assert warmed == [torch.device("cuda", 2)]

    # Live warmup=False with uninitialized CUDA must neither initialize CUDA nor pin to cuda:0.
    calls.clear()
    warmed.clear()
    builder_cold = PreparedSwaSlotBuilder(**_CONFIG, device="cuda", warmup=False)
    assert calls == []
    assert warmed == []
    assert builder_cold.device == torch.device("cuda")
    assert builder_cold.device.index is None

    with FakeTensorMode():
        p1, r1, t1 = _inputs(device="cuda:1")
        p0, r0, t0 = _inputs(device="cuda:0")
        p_cpu, r_cpu, t_cpu = _inputs(device="cpu")
        s1, l1 = builder_cold(p1, r1, t1)
        s0, l0 = builder_cold(p0, r0, t0)
        assert s1.device == l1.device == torch.device("cuda", 1)
        assert s0.device == l0.device == torch.device("cuda", 0)
        with pytest.raises(ValueError, match="device"):
            builder_cold(p_cpu, r_cpu, t_cpu)
        with pytest.raises(ValueError, match="device"):
            builder_warm(p0, r0, t0)
        p2, r2, t2 = _inputs(device="cuda:2")
        s2, l2 = builder_warm(p2, r2, t2)
        assert s2.device == l2.device == torch.device("cuda", 2)

        # Bare "cuda" with explicit output buffer on cuda:1 adopts cuda:1.
        idx1 = torch.empty((3, 16), dtype=torch.int32, device="cuda:1")
        builder_bound = PreparedSwaSlotBuilder(**_CONFIG, device="cuda", extra_selected_indices=idx1, warmup=False)
        assert builder_bound.device == torch.device("cuda", 1)

    # Validation failure must still happen before calling current_device() for warmup.
    calls.clear()
    with pytest.raises(ValueError, match="window_size"):
        PreparedSwaSlotBuilder(page_size=64, window_size=0, device="cuda", warmup=True)
    assert calls == []


@pytest.mark.parametrize("name", ["positions", "requests", "page_tables", "extra_selected_indices", "extra_selected_lengths"])
def test_non_tensor_rejected_before_allocation(fake_inputs, monkeypatch, name):
    args = dict(zip(("positions", "requests", "page_tables"), fake_inputs, strict=True))
    args[name] = object()
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(**args, **_CONFIG)
    if name.startswith("extra_selected"):
        with pytest.raises(ValueError, match=name):
            PreparedSwaSlotBuilder(**_CONFIG, **{name: args[name]})
    else:
        with pytest.raises(ValueError, match=name):
            PreparedSwaSlotBuilder(**_CONFIG)(**args)


@pytest.mark.parametrize(
    "name,shape,dtype,strides",
    [
        ("positions", (), torch.int64, None),
        ("positions", (3, 1), torch.int64, None),
        ("positions", (3,), torch.float32, None),
        ("positions", (3,), torch.int64, (2,)),
        ("positions", (2**31,), torch.int64, None),
        ("requests", (), torch.int32, None),
        ("requests", (3, 1), torch.int32, None),
        ("requests", (2,), torch.int32, None),
        ("requests", (3,), torch.int16, None),
        ("requests", (3,), torch.int32, (2,)),
        ("page_tables", (2,), torch.int32, None),
        ("page_tables", (0, 2), torch.int32, None),
        ("page_tables", (2, 0), torch.int32, None),
        ("page_tables", (2, 2), torch.int64, None),
        ("page_tables", (2, 2), torch.int32, (4, 2)),
        ("page_tables", (2**31, 1), torch.int32, None),
        ("page_tables", (1, 2**31), torch.int32, None),
    ],
)
def test_invalid_inputs_precede_output_allocation(fake_inputs, monkeypatch, name, shape, dtype, strides):
    args = dict(zip(("positions", "requests", "page_tables"), fake_inputs, strict=True))
    args[name] = (torch.empty(shape, dtype=dtype, device="cuda:0") if strides is None else
                  torch.empty_strided(shape, strides, dtype=dtype, device="cuda:0"))
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(**args, **_CONFIG)


def test_negative_table_stride_rejected_before_allocation(fake_inputs, monkeypatch):
    # PyTorch does not construct negative-stride views. Expose the stride on the fake table only.
    table = fake_inputs[2]
    monkeypatch.setattr(table, "stride", lambda dim=None: (-5, 1) if dim is None else (-5, 1)[dim])
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="page_tables.*stride"):
        build_swa_slots(*fake_inputs, **_CONFIG)


@pytest.mark.parametrize(
    "name,shape,dtype,strides",
    [
        ("extra_selected_indices", (3,), torch.int32, None),
        ("extra_selected_indices", (3, 16), torch.int64, None),
        ("extra_selected_indices", (3, 9), torch.int32, None),
        ("extra_selected_indices", (3, 15), torch.int32, None),
        ("extra_selected_indices", (3, 16), torch.int32, (32, 2)),
        ("extra_selected_indices", (3, 16), torch.int32, (15, 1)),
        ("extra_selected_indices", (3, 16), torch.int32, (0, 1)),
        ("extra_selected_indices", (2**31, 16), torch.int32, None),
        ("extra_selected_indices", (3, 2**31), torch.int32, None),
        ("extra_selected_lengths", (), torch.int32, None),
        ("extra_selected_lengths", (3, 1), torch.int32, None),
        ("extra_selected_lengths", (3,), torch.int64, None),
        ("extra_selected_lengths", (3,), torch.int32, (2,)),
        ("extra_selected_lengths", (2**31,), torch.int32, None),
    ],
)
def test_invalid_output_precedes_sibling_allocation(fake_inputs, monkeypatch, name, shape, dtype, strides):
    output = (torch.empty(shape, dtype=dtype, device="cuda:0") if strides is None else
              torch.empty_strided(shape, strides, dtype=dtype, device="cuda:0"))
    config = {**_CONFIG, name: output}
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(*fake_inputs, **config)
    with pytest.raises(ValueError, match=name):
        PreparedSwaSlotBuilder(**config)


def test_cpu_operands_rejected_before_allocation(monkeypatch):
    args = _inputs(device="cpu")
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="CUDA"):
        build_swa_slots(*args, **_CONFIG)


@pytest.mark.parametrize("name", ["positions", "requests", "page_tables", "extra_selected_indices", "extra_selected_lengths"])
def test_mixed_devices_rejected_before_allocation(fake_inputs, monkeypatch, name):
    args = dict(zip(("positions", "requests", "page_tables"), fake_inputs, strict=True))
    if name in args:
        args[name] = torch.empty_like(args[name], device="cuda:1")
    else:
        shape = (3, 16) if name == "extra_selected_indices" else (3,)
        args[name] = torch.empty(shape, dtype=torch.int32, device="cuda:1")
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="device"):
        build_swa_slots(**args, **_CONFIG)
    if name.startswith("extra_selected"):
        with pytest.raises(ValueError, match="device"):
            PreparedSwaSlotBuilder(**_CONFIG, device="cuda:0", **{name: args[name]})


@pytest.mark.parametrize("name", ["extra_selected_indices", "extra_selected_lengths"])
def test_output_token_capacity_is_checked_at_binding_and_call(fake_inputs, monkeypatch, name):
    outputs = dict(extra_selected_indices=torch.empty((3, 16), dtype=torch.int32, device="cuda:0"),
                   extra_selected_lengths=torch.empty(3, dtype=torch.int32, device="cuda:0"))
    outputs[name] = outputs[name].narrow(0, 0, 2)
    bound = PreparedSwaSlotBuilder(**_CONFIG, **{name: outputs[name]})
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="extra_selected_lengths"):
        PreparedSwaSlotBuilder(**_CONFIG, **outputs)
    with pytest.raises(ValueError, match=name):
        bound(*fake_inputs)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(*fake_inputs, **_CONFIG, **{name: outputs[name]})


@pytest.mark.parametrize("name", ["positions_dtype", "requests_dtype"])
def test_invalid_prepared_dtypes(name):
    with pytest.raises(ValueError, match=name):
        PreparedSwaSlotBuilder(**_CONFIG, **{name: torch.float32})


@pytest.mark.parametrize("functional", [False, True])
def test_prepared_signature_rejected_before_allocation(fake_inputs, monkeypatch, functional):
    positions, requests, table = fake_inputs
    builder = PreparedSwaSlotBuilder(
        **_CONFIG, extra_selected_indices=torch.empty((3, 16), dtype=torch.int32, device="cuda:0"),
        extra_selected_lengths=torch.empty(3, dtype=torch.int32, device="cuda:0"),
    )
    if functional:
        builder.functional()
    scalar = torch.empty((), dtype=torch.int64, device="cuda:0")
    other_device = _inputs(device="cuda:1")
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="positions.*1D"):
        builder(scalar, requests, table)
    with pytest.raises(ValueError, match="positions.*dtype"):
        builder(requests, requests, table)
    with pytest.raises(ValueError, match="requests.*dtype"):
        builder(positions, positions, table)
    with pytest.raises(ValueError, match="device"):
        builder(*other_device)


def test_overlapping_outputs_and_input_views_fail_before_allocation(fake_inputs, monkeypatch):
    positions, requests, table = fake_inputs
    arena = torch.empty(64, dtype=torch.int32, device="cuda:0")
    indices = arena.as_strided((3, 16), (20, 1))
    lengths = arena.narrow(0, 55, 3)
    outputs = dict(extra_selected_indices=indices, extra_selected_lengths=lengths)
    builder = PreparedSwaSlotBuilder(**_CONFIG, extra_selected_indices=indices)
    aliased_table = arena.as_strided((2, 2), (5, 1), 49)
    words = torch.empty(8, dtype=torch.int64, device="cuda:0")
    offset_positions = words.narrow(0, 1, 3)
    aliased_lengths = words.view(torch.int32).narrow(0, 7, 3)
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match="overlap"):
        PreparedSwaSlotBuilder(**_CONFIG, **outputs)
    with pytest.raises(ValueError, match="overlap"):
        build_swa_slots(*fake_inputs, **_CONFIG, **outputs)
    with pytest.raises(ValueError, match="overlap"):
        builder(*fake_inputs, extra_selected_lengths=lengths)
    with pytest.raises(ValueError, match="extra_selected_indices.*overlap"):
        builder(positions, requests, aliased_table)
    with pytest.raises(ValueError, match="extra_selected_lengths.*overlap"):
        build_swa_slots(offset_positions, requests, table, **_CONFIG, extra_selected_lengths=aliased_lengths)
    with pytest.raises(ValueError, match="extra_selected_lengths.*overlap"):
        build_swa_slots(*fake_inputs, **_CONFIG, extra_selected_lengths=requests)


def test_real_aliases_across_distinct_storage_wrappers():
    backing = bytearray(48)
    left = torch.frombuffer(backing, dtype=torch.int64, count=3, offset=8)
    right = torch.frombuffer(backing, dtype=torch.int32, count=4, offset=28)
    assert left.untyped_storage()._cdata != right.untyped_storage()._cdata
    assert swa._spans_overlap(left, right)
    assert not swa._spans_overlap(left, right[1:])
    assert not swa._spans_overlap(left[:0], left)


@pytest.mark.parametrize("tokens", [0, 1])
def test_single_or_empty_output_allows_zero_row_stride(tokens):
    with FakeTensorMode():
        positions, requests, _ = _inputs(tokens)
        tables = torch.empty_strided((2, 2), (0, 1), dtype=torch.int32, device="cuda:0")
        indices = torch.empty_strided((tokens, 16), (0, 1), dtype=torch.int32, device="cuda:0")
        builder = PreparedSwaSlotBuilder(**_CONFIG, extra_selected_indices=indices)
        result, lengths = builder(positions, requests, tables)
        assert result is indices and lengths.shape == (tokens,)


@pytest.mark.parametrize("guard_device", [False, True])
@pytest.mark.parametrize("path", ["direct", "bound", "functional", "unbound"])
def test_fake_calls_and_fx_preserve_custom_op(monkeypatch, path, guard_device):
    def forbid_cuda(*args, **kwargs):
        raise AssertionError("fake slot selection must not enter a physical CUDA device context")

    def invoke(p, r, table, indices, lengths):
        if path == "direct":
            return build_swa_slots(p, r, table, page_size=64, window_size=10)
        outputs = {} if path == "unbound" else dict(extra_selected_indices=indices, extra_selected_lengths=lengths)
        builder = PreparedSwaSlotBuilder(**_CONFIG, device="cuda:0", warmup=True, **outputs)
        if path == "functional":
            builder.functional()
        return builder(p, r, table)

    with FakeTensorMode() as mode:
        assert detect_fake_mode() is mode
        inputs = _inputs()
        arena = torch.empty(59, dtype=torch.int32, device="cuda:0")
        indices = arena.as_strided((3, 16), (20, 1))
        lengths = arena.narrow(0, 56, 3)
        if guard_device:
            monkeypatch.setattr(torch.cuda, "device", forbid_cuda)
        slots, counts = invoke(*inputs, indices, lengths)
        assert slots.shape == (3, 16) and counts.shape == (3,)
        assert slots.dtype == counts.dtype == torch.int32
        assert slots.device == counts.device == inputs[0].device
        assert (slots is indices) == (path == "bound")
        assert (counts is lengths) == (path == "bound")
        gm = make_fx(invoke, tracing_mode="fake")(*inputs, indices, lengths)
        calls = [node for node in gm.graph.nodes if node.target is torch.ops.flare.build_swa_slots.default]
        assert len(calls) == 1
        output = next(node for node in gm.graph.nodes if node.op == "output")
        assert tuple(output.args[0]) == calls[0].args[3:5]


@pytest.mark.parametrize("ring_capacity", [0, 128])
def test_interpreted_extremes_keep_all_signed_lanes_in_range(monkeypatch, ring_capacity):
    from triton.runtime.interpreter import InterpretedFunction, interpreter_builder

    # Masked lanes leave no output evidence. Compare the interpreter's int64 arithmetic
    # against Python integers before masks can hide a wrapped position.
    binary_op = interpreter_builder.binary_op
    observed_max = False

    def checked_binary_op(lhs, rhs, op):
        nonlocal observed_max
        result = binary_op(lhs, rhs, op)
        if lhs.data.dtype == np.int64 and op in (np.add, np.subtract, np.multiply):
            exact = op(lhs.data.astype(object), rhs.data.astype(object))
            np.testing.assert_array_equal(result.data, exact)
            if op is np.add and (exact == 2**63 - 1).any():
                observed_max = True
        return result

    monkeypatch.setattr(interpreter_builder, "binary_op", checked_binary_op)
    positions = torch.tensor([-(2**63), 0, 2**63 - 2, 2**63 - 1], dtype=torch.int64)
    requests = torch.zeros(4, dtype=torch.int32)
    table = torch.tensor([[2, 0]], dtype=torch.int32)
    indices = torch.full((4, 16), 777, dtype=torch.int32)
    lengths = torch.full((4,), 777, dtype=torch.int32)
    kernel = InterpretedFunction(swa._swa_slot_builder_kernel.fn)
    kernel[(4,)](positions, requests, table, indices, lengths, 1, 1, 2, 16, 1, 1, 2, 64, 10, ring_capacity, 16, BLOCK_W=16)
    expected = torch.full_like(indices, -1)
    expected[1, 0] = 128
    if ring_capacity:
        expected[2, :10] = torch.arange(53, 63)
        expected[3, :10] = torch.arange(54, 64)
    assert observed_max
    assert torch.equal(indices, expected)
    assert lengths.tolist() == [0, 1, 10, 10]


def test_interpreted_physical_slot_int32_overflow_maps_to_invalid():
    from triton.runtime.interpreter import InterpretedFunction

    page_size = 64
    max_valid_page = (2**31 - 1) // page_size
    positions = torch.tensor([63, 127, 191], dtype=torch.int64)
    requests = torch.zeros(3, dtype=torch.int32)
    table = torch.tensor([[max_valid_page, max_valid_page + 1, 1 << 26]], dtype=torch.int32)
    indices = torch.full((3, 16), 777, dtype=torch.int32)
    lengths = torch.full((3,), 777, dtype=torch.int32)
    kernel = InterpretedFunction(swa._swa_slot_builder_kernel.fn)
    kernel[(3,)](positions, requests, table, indices, lengths, 1, 1, 3, 16, 1, 1, 3, page_size, 4, 0, 16, BLOCK_W=16)

    expected = torch.full_like(indices, -1)
    expected[0, :4] = torch.arange(max_valid_page * page_size + 60, max_valid_page * page_size + 64, dtype=torch.int32)
    assert int(expected[0, 3]) == 2**31 - 1
    assert torch.equal(indices, expected)
    assert lengths.tolist() == [4, 4, 4]


def test_out_of_context_fake_tensors_allocate_fake_outputs():
    with FakeTensorMode():
        positions, requests, tables = _inputs()
    was_initialized = torch.cuda.is_initialized()
    indices, lengths = build_swa_slots(positions, requests, tables, **_CONFIG)
    assert isinstance(indices, FakeTensor) and isinstance(lengths, FakeTensor)
    assert indices.shape == (3, 16) and lengths.shape == (3,)
    assert indices.dtype == lengths.dtype == torch.int32
    assert indices.device == lengths.device == positions.device
    assert torch.cuda.is_initialized() == was_initialized


@pytest.mark.parametrize("name", ["positions", "requests", "page_tables", "extra_selected_indices", "extra_selected_lengths"])
def test_non_strided_tensors_raise_value_error_before_allocation(fake_inputs, monkeypatch, name):
    args = dict(zip(("positions", "requests", "page_tables"), fake_inputs, strict=True))
    shape = (2, 2) if name == "page_tables" else ((3, 16) if name == "extra_selected_indices" else (3,))
    sparse = torch.sparse_coo_tensor(
        torch.zeros((len(shape), 0), dtype=torch.int64),
        torch.empty(0, dtype=torch.int32),
        size=shape,
        dtype=torch.int32,
        check_invariants=False,
    )
    args[name] = sparse
    _forbid_alloc(monkeypatch)
    with pytest.raises(ValueError, match=name):
        build_swa_slots(**args, **_CONFIG)
    if name.startswith("extra_selected"):
        with pytest.raises(ValueError, match=name):
            PreparedSwaSlotBuilder(**_CONFIG, **{name: sparse})


@pytest.mark.parametrize("name", ["page_size", "window_size", "max_window", "ring_capacity"])
def test_tensor_scalar_argument_does_not_repr_tensor(monkeypatch, name):
    class _NoReprTensor(torch.Tensor):
        def __repr__(self):
            raise AssertionError("scalar validation must not format tensor contents")

    bad = torch.empty((), dtype=torch.float32).as_subclass(_NoReprTensor)
    with FakeTensorMode():
        inputs = _inputs()
        _forbid_alloc(monkeypatch)
        with pytest.raises(ValueError, match=name):
            build_swa_slots(*inputs, **{**_CONFIG, name: bad})
        with pytest.raises(ValueError, match=name):
            PreparedSwaSlotBuilder(**{**_CONFIG, name: bad}, device="cuda:0")


@pytest.mark.parametrize("pass_outputs", [False, True])
def test_torch_export_dynamic_tokens_preserves_custom_op(pass_outputs):
    class _Module(torch.nn.Module):
        def forward(self, positions, requests, tables, indices=None, lengths=None):
            return build_swa_slots(
                positions,
                requests,
                tables,
                **_CONFIG,
                extra_selected_indices=indices,
                extra_selected_lengths=lengths,
            )

    t_dim = torch.export.Dim("t", min=1, max=16)
    with FakeTensorMode():
        positions, requests, tables = _inputs(tokens=4)
        if pass_outputs:
            indices = torch.empty((4, 16), dtype=torch.int32, device="cuda:0")
            lengths = torch.empty((4,), dtype=torch.int32, device="cuda:0")
            args = (positions, requests, tables, indices, lengths)
            dynamic_shapes = ({0: t_dim}, {0: t_dim}, None, {0: t_dim}, {0: t_dim})
        else:
            args = (positions, requests, tables)
            dynamic_shapes = ({0: t_dim}, {0: t_dim}, None)
        ep = torch.export.export(_Module(), args, dynamic_shapes=dynamic_shapes)
    calls = [node for node in ep.graph.nodes if node.target is torch.ops.flare.build_swa_slots.default]
    assert len(calls) == 1


@pytest.mark.parametrize("position_type", ["*i64", "*i32"])
def test_offline_sm120_ptx_and_cubin(position_type):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline SM120 compilation requires the Triton JIT compiler")
    signature = {
        "positions_ptr": position_type,
        "requests_ptr": "*i32",
        "page_tables_ptr": "*i32",
        "out_indices_ptr": "*i32",
        "out_lengths_ptr": "*i32",
        "pos_stride": "i32",
        "req_stride": "i32",
        "pt_stride_row": "i32",
        "out_stride_row": "i32",
        "out_len_stride": "i32",
        "max_requests": "i32",
        "max_pages": "i32",
        "page_size": "i32",
        "window_size": "i32",
        "ring_capacity": "i32",
        "out_width": "i32",
    }
    compiled = triton_compile(
        ASTSource(fn=swa._swa_slot_builder_kernel, signature=signature, constexprs={"BLOCK_W": 128}),
        target=GPUTarget("cuda", 120, 32),
        options=dict(swa._BASE_LAUNCH_OPTIONS),
    )
    ptx = compiled.asm["ptx"]
    assert ".target sm_120" in ptx and compiled.name in ptx
    assert "ld.global" in ptx and "st.global" in ptx
    assert compiled.asm["cubin"].startswith(b"\x7fELF")
