# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated compression contracts, tracing and CPU execution of the Triton kernels."""

import contextlib
import itertools
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.runtime.interpreter import interpreter_builder

from hyperflare_recipes.components import gated_compression as gc


def operands(device, *, tokens=3, requests=2, ratio=4, head=8):
    def empty(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=device)

    factor = 2 if ratio == 4 else 1
    width, extent = head * factor, ratio * factor
    metadata = SimpleNamespace(
        requests=empty(tokens, dtype=torch.int64), positions=empty(tokens, dtype=torch.int64),
        starts=empty(requests, dtype=torch.int64), state_rows=empty(requests, dtype=torch.int64),
        query_start_loc=empty(requests + 1, dtype=torch.int32),
    )
    return SimpleNamespace(
        values=empty(tokens, width), scores=empty(tokens, width), ape=empty(ratio, width),
        state_values=empty(3, extent, width), state_scores=empty(3, extent, width),
        metadata=metadata, output=empty(tokens, head), ratio=ratio, counts=empty(requests, dtype=torch.int32),
    )


def pool(x):
    gc.pool_gated(x.values, x.scores, x.ape, x.state_values, x.state_scores, x.metadata, x.output, ratio=x.ratio)


def commit(x):
    gc.commit_gated(x.values, x.scores, x.state_values, x.state_scores, x.metadata, x.counts)


@pytest.fixture
def fake():
    with FakeTensorMode():
        yield operands("cuda:0")


@pytest.mark.parametrize("run", [pool, commit])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_requires_cuda_even_for_empty_inputs(run, device):
    with pytest.raises(ValueError, match="CUDA"):
        run(operands(device, tokens=0))


@pytest.mark.parametrize("ratio", [True, False, 0, -4, 6, 4.0])
def test_invalid_ratio(fake, ratio):
    fake.ratio = ratio
    with pytest.raises(ValueError, match="power of two"):
        pool(fake)


@pytest.mark.parametrize("run", [pool, commit])
@pytest.mark.parametrize("field,shape", [
    ("values", (3, 2, 8)), ("scores", (3,)), ("scores", (3, 15)), ("scores", (2, 16)),
    ("state_values", (3, 128)), ("state_scores", (0, 8, 16)), ("state_values", (3, 0, 16)),
    ("state_scores", (3, 8, 2, 7)), ("state_scores", (4, 8, 16)), ("state_values", (3, 7, 16)),
])
def test_invalid_geometry(fake, run, field, shape):
    setattr(fake, field, fake.values.new_empty(shape))
    with pytest.raises(ValueError, match="values|scores"):
        run(fake)


@pytest.mark.parametrize("run", [pool, commit])
@pytest.mark.parametrize("field", ["values", "scores", "state_values", "state_scores"])
@pytest.mark.parametrize("defect", ["device", "dtype", "stride", "layout"])
def test_operand_contracts(fake, run, field, defect):
    tensor = getattr(fake, field)
    if defect == "device":
        bad = torch.empty(tensor.shape, device="cuda:1")
    elif defect == "dtype":
        bad = tensor.to(torch.int32)
    elif defect == "stride":
        bad = tensor.new_empty((*tensor.shape, 2))[..., 0]
    else:
        bad = torch.empty(tensor.shape, device=tensor.device, layout=torch.sparse_coo)
    setattr(fake, field, bad)
    with pytest.raises(ValueError, match=field if field != "values" else "values|scores"):
        run(fake)


@pytest.mark.parametrize("run", [pool, commit])
@pytest.mark.parametrize("field", ["state_values", "state_scores"])
@pytest.mark.parametrize("head_stride", [7, 9])
def test_history_heads_must_be_packed(fake, run, field, head_stride):
    setattr(fake, field, torch.empty_strided((3, 8, 2, 8), (192, 24, head_stride, 1), device="cuda:0"))
    with pytest.raises(ValueError, match="packed"):
        run(fake)


@pytest.mark.parametrize("field", ["state_values", "state_scores"])
@pytest.mark.parametrize("strides", [(128, 15, 1), (127, 16, 1), (128, 0, 1), (0, 16, 1)])
def test_commit_rejects_overlapping_rows_or_slots(fake, field, strides):
    setattr(fake, field, torch.empty_strided((3, 8, 16), strides, device="cuda:0"))
    with pytest.raises(ValueError, match="non-overlapping"):
        commit(fake)


@pytest.mark.parametrize("field", ["values", "scores"])
@pytest.mark.parametrize("src,dst", [
    (torch.float32, torch.float16), (torch.float32, torch.bfloat16), (torch.float32, torch.float8_e4m3fn),
    (torch.float8_e4m3fn, torch.bfloat16), (torch.int32, torch.int32),
])
def test_commit_rejects_incompatible_dtypes(fake, field, src, dst):
    setattr(fake, field, getattr(fake, field).to(src))
    setattr(fake, "state_" + field, getattr(fake, "state_" + field).to(dst))
    with pytest.raises(ValueError, match="dtype"):
        commit(fake)


@pytest.mark.parametrize("field,shape", [
    ("output", (3,)), ("output", (2, 8)), ("output", (3, 0)), ("output", (3, 16)),
    ("ape", (64,)), ("ape", (8, 16)), ("ape", (4, 8)),
])
def test_pool_geometry(fake, field, shape):
    setattr(fake, field, fake.values.new_empty(shape))
    with pytest.raises(ValueError, match=field):
        pool(fake)


@pytest.mark.parametrize("field", ["ape", "output"])
@pytest.mark.parametrize("defect", ["device", "stride", "dtype", "layout"])
def test_pool_matrix_contracts(fake, field, defect):
    value = getattr(fake, field)
    if defect == "device":
        bad = torch.empty(value.shape, device="meta")
    elif defect == "stride":
        bad = value.new_empty((*value.shape, 2))[..., 1]
    elif defect == "layout":
        bad = torch.empty(value.shape, device=value.device, layout=torch.sparse_coo)
    else:
        bad = value.double()
    setattr(fake, field, bad)
    with pytest.raises(ValueError, match=field):
        pool(fake)


def test_pool_window_and_output_strides(fake):
    fake.output = torch.empty_strided((3, 8), (7, 1), device="cuda:0")
    with pytest.raises(ValueError, match="non-overlapping"):
        pool(fake)
    fake.output = fake.values.new_empty((3, 8))
    fake.state_values = fake.state_values[:, :4]
    fake.state_scores = fake.state_scores[:, :4]
    with pytest.raises(ValueError, match="window"):
        pool(fake)


_REQUEST_FIELDS = ("starts", "state_rows", "query_start_loc")


@pytest.mark.parametrize("run,field", [
    *((pool, field) for field in (*_REQUEST_FIELDS, "requests", "positions")),
    *((commit, field) for field in (*_REQUEST_FIELDS, "counts")),
])
@pytest.mark.parametrize("defect", ["length", "ndim", "float", "bool", "uint64", "stride", "device", "layout"])
def test_index_contracts(fake, run, field, defect):
    owner = fake if field == "counts" else fake.metadata
    value = getattr(owner, field)
    if defect == "length":
        n = {"counts": 3, "query_start_loc": 1}.get(field, value.numel() - 1)
        bad = value.new_empty((n,))
    elif defect == "ndim":
        bad = value[:, None]
    elif defect == "stride":
        bad = value.new_empty((value.numel(), 2))[:, 0]
    elif defect == "device":
        bad = torch.empty_like(value, device="cuda:1")
    elif defect == "layout":
        bad = torch.empty(value.shape, device=value.device, dtype=value.dtype, layout=torch.sparse_coo)
    else:
        bad = value.to({"bool": torch.bool, "float": torch.float32, "uint64": torch.uint64}[defect])
    setattr(owner, field, bad)
    with pytest.raises(ValueError, match=field):
        run(fake)


@pytest.mark.parametrize("field", ["values", "scores", "ape", "state_values", "state_scores",
                                   "requests", "positions", *_REQUEST_FIELDS])
def test_pool_output_must_not_alias_reads(fake, field):
    if hasattr(fake.metadata, field):
        index = getattr(fake.metadata, field)
        setattr(fake.metadata, field, fake.output.view(index.dtype).flatten()[:index.numel()])
    else:
        fake.output = getattr(fake, field).view(-1)[1:25].view(3, 8)
    with pytest.raises(ValueError, match="overlap"):
        pool(fake)


@pytest.mark.parametrize("destination", ["state_values", "state_scores"])
@pytest.mark.parametrize("field", ["values", "scores", "counts", *_REQUEST_FIELDS])
def test_commit_destination_must_not_alias_reads(fake, destination, field):
    owner = fake.metadata if field in _REQUEST_FIELDS else fake
    value = getattr(owner, field)
    storage = getattr(fake, destination).view(value.dtype).flatten()
    setattr(owner, field, storage[1:1 + value.numel()].view(value.shape))
    with pytest.raises(ValueError, match="overlap"):
        commit(fake)


@pytest.mark.parametrize("device", ["meta", "cpu"])
def test_byte_aliases_with_offsets_and_shared_pitch(device):
    backing = torch.empty((4, 192), device=device, dtype=torch.uint8)
    left = backing[:, :64].view(torch.float32).view(4, 2, 8)
    gc._check_disjoint(left, backing[:, 64:128], backing[:0])
    with pytest.raises(ValueError, match="overlap"):
        gc._check_disjoint(left, backing[:, 63:127])
    with pytest.raises(ValueError, match="overlap"):
        gc._check_disjoint(left, backing[1:, :64])


def test_storage_guard_checks_runtime_addresses_without_mutation():
    storage = torch.zeros(64)
    guard = torch.compile(lambda a, b: gc._guard_storage(a, [], [b]), backend="eager", fullgraph=True, dynamic=False)
    guard(storage[:24], storage[24:48])
    with pytest.raises(ValueError, match="overlap"):
        guard(storage[:24], storage[23:47])
    assert storage.count_nonzero() == 0

    # Verify Inductor preserves caller storage addresses for both separate and shared-backing views.
    for warmed in (
        (torch.zeros(16), torch.zeros(16), torch.zeros(16)),
        (storage[:16], storage[16:32], storage[32:48]),
    ):
        compiled = torch.compile(
            lambda a, b, c: gc._guard_storage(a, [b], [c]), backend="inductor", fullgraph=True, dynamic=False
        )
        compiled(*warmed)
        with pytest.raises(ValueError, match="overlap"):
            compiled(storage[:16], storage[8:24], storage[32:48])
        with pytest.raises(ValueError, match="overlap"):
            compiled(storage[:16], storage[16:32], storage[24:40])
        with pytest.raises(ValueError, match="overlap"):
            compiled(storage[:16], storage[16:32], storage[8:24])
    assert storage.count_nonzero() == 0


def test_byte_span_unwraps_python_and_cpp_functional_tensors():
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    def check_views(base):
        mode = FunctionalTensorMode()
        left = base[:16]
        right = base[16:32]
        overlap = base[8:24]
        cpp_left = torch._to_functional_tensor(left)
        cpp_right = torch._to_functional_tensor(right)
        cpp_overlap = torch._to_functional_tensor(overlap)
        py_left = FunctionalTensor(torch._to_functional_tensor(left), mode)
        py_right = FunctionalTensor(torch._to_functional_tensor(right), mode)
        py_overlap = FunctionalTensor(torch._to_functional_tensor(overlap), mode)

        gc._check_disjoint(cpp_left, cpp_right)
        gc._check_disjoint(py_left, py_right)
        gc._check_disjoint(cpp_left, py_right)
        with pytest.raises(ValueError, match="overlap"):
            gc._check_disjoint(cpp_left, cpp_overlap)
        with pytest.raises(ValueError, match="overlap"):
            gc._check_disjoint(py_left, py_overlap)
        with pytest.raises(ValueError, match="overlap"):
            gc._check_disjoint(py_left, cpp_overlap)

    real_base = torch.zeros(32, 8)
    check_views(real_base)
    # Pending functionalized mutation on a sibling view must sync before reading inner storage.
    root = torch._to_functional_tensor(real_base.clone())
    torch._enable_functionalization(reapply_views=True)
    try:
        left, overlap, right = root[:16], root[8:24], root[16:]
        left.add_(1.0)
    finally:
        torch._disable_functionalization()
    with pytest.raises(ValueError, match="overlap"):
        gc._check_disjoint(left, overlap)
    gc._check_disjoint(left, right)
    with FakeTensorMode():
        check_views(torch.empty((32, 8), device="cuda:0"))


@pytest.mark.parametrize("tokens,requests", [(0, 2), (0, 0), (3, 0)])
def test_empty_inputs_validate_without_launch(monkeypatch, tokens, requests):
    monkeypatch.setattr(torch.library, "wrap_triton", lambda _: pytest.fail("empty launch"))
    with FakeTensorMode():
        x = operands("cuda:0", tokens=tokens, requests=requests)
        if not tokens:
            pool(x)
            x.ape = x.ape[:, :8]
            with pytest.raises(ValueError, match="ape"):
                pool(x)
        commit(x)
        x.state_scores = x.state_values
        with pytest.raises(ValueError, match="overlap"):
            commit(x)
        x = operands("cuda:0", tokens=tokens, requests=requests)
        x.state_values = x.state_values[:, :0]
        x.state_scores = x.state_scores[:, :0]
        with pytest.raises(ValueError, match="extent"):
            commit(x)
        with pytest.raises(ValueError, match="positive width"):
            commit(operands("cuda:0", tokens=tokens, head=0))


def test_fake_launch_context_does_not_initialize_cuda(monkeypatch):
    with FakeTensorMode():
        x = operands("cuda:1")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert isinstance(gc._launch_device_context(x.values.device), contextlib.nullcontext)
    assert isinstance(gc._launch_device_context(x.values.device, x.values), contextlib.nullcontext)
    assert isinstance(gc._launch_device_context(torch.device("cpu")), contextlib.nullcontext)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="make_fx requires a JIT kernel")
@pytest.mark.parametrize("trailing_loc", [False, True])
def test_trace_shared_projection_and_packed_continuation_fields(fake, trailing_loc):
    projected = fake.values.new_empty((3, 40))
    fake.values, fake.scores = projected[:, :16], projected[:, 16:32]
    backing = fake.values.new_empty((3, 272))
    fake.state_values = backing[:, :128].view(3, 8, 2, 8)
    fake.state_scores = backing[:, 128:256].view(3, 8, 16)
    if not trailing_loc:
        fake.metadata.query_start_loc = fake.metadata.query_start_loc[:-1]
    fake.counts = fake.counts[:1]

    def step():
        pool(fake)
        commit(fake)

    graph = make_fx(step)().graph
    guard = torch.ops.flare.gated_compression_guard_storage.default
    launch = torch.ops.higher_order.triton_kernel_wrapper_mutation
    assert [n.target for n in graph.nodes if n.target in (guard, launch)] == [guard, launch, guard, launch]
    assert not any(node.target == torch.ops.aten.clone.default for node in graph.nodes)
    fake.state_scores = backing[:, 127:255].view(3, 8, 16)
    with pytest.raises(ValueError, match="overlap"):
        commit(fake)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="export requires a JIT kernel")
def test_non_strict_export_preserves_storage_guards(fake):
    class Step(torch.nn.Module):
        def forward(self, values, scores, ape, sv, ss, output, counts, **indices):
            metadata = SimpleNamespace(**indices)
            gc.pool_gated(values, scores, ape, sv, ss, metadata, output, ratio=4)
            gc.commit_gated(values, scores, sv, ss, metadata, counts)
            return output, sv, ss

    args = (fake.values, fake.scores, fake.ape, fake.state_values, fake.state_scores, fake.output, fake.counts)
    program = torch.export.export(Step(), args, vars(fake.metadata), strict=False)
    guard = torch.ops.flare.gated_compression_guard_storage.default
    assert sum(n.target is guard for n in program.graph.nodes) == 2


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="fake execution requires a JIT kernel")
def test_singletons_and_step5_cache_conversion():
    with FakeTensorMode():
        x = operands("cuda:0", tokens=1, requests=1, ratio=1)
        x.output = torch.empty_strided((1, 8), (0, 1), device="cuda:0")
        x.metadata.starts = torch.empty_strided((1,), (0,), dtype=torch.int64, device="cuda:0")
        x.state_values = torch.empty_strided((1, 1, 1, 8), (0, 0, 0, 1), device="cuda:0")
        x.state_scores = torch.empty_like(x.state_values)
        pool(x)
        commit(x)
        x.values, x.scores = x.values.bfloat16(), x.scores.bfloat16()
        x.state_values, x.state_scores = (t.to(torch.float8_e4m3fn) for t in (x.state_values, x.state_scores))
        commit(x)
        x.scores = x.scores.float()
        with pytest.raises(ValueError, match="dtype"):
            commit(x)


@pytest.mark.parametrize("ratio,head", [(True, 128), (4.0, 128), (8, 128), (4, True), (128, 512.0), (128, 64)])
def test_prepared_geometry(ratio, head):
    spec = SimpleNamespace(ratio=ratio, head_dim=head)
    with pytest.raises(ValueError, match="C4/C128"):
        gc.PreparedGatedCompressor(spec, {}, None, None, None, None, session=None, name="compressor")


def test_functional_compressor_requires_metadata_and_slots():
    compressor = gc.PreparedGatedCompressor.__new__(gc.PreparedGatedCompressor)
    compressor.metadata = None
    with pytest.raises(ValueError, match="metadata"):
        compressor(None, emitted=torch.empty(0, dtype=torch.bool))
    with pytest.raises(ValueError, match="slots"):
        compressor(None, metadata=SimpleNamespace())


def test_functional_compressor_requires_slots_for_shared_emissions():
    compressor = gc.PreparedGatedCompressor.__new__(gc.PreparedGatedCompressor)
    compressor.metadata = None
    with pytest.raises(ValueError, match="shared emission flags require emitted slots"):
        compressor(None, metadata=SimpleNamespace(), emitted=torch.tensor([True]), emitted_slots=None)


def test_functional_compressor_requires_projected_inputs():
    compressor = gc.PreparedGatedCompressor.__new__(gc.PreparedGatedCompressor)
    compressor.metadata = None
    compressor.projected = True
    with pytest.raises(ValueError, match="projected compressor call requires projected values and scores"):
        compressor(None, metadata=SimpleNamespace(), slots=torch.tensor([0]))


def launch_pool(x):
    m, v, s, sv, ss = x.metadata, x.values, x.scores, x.state_values, x.state_scores
    tokens, head = x.output.shape
    return gc._pool[(tokens, triton.cdiv(head, 32))](
        v, s, x.ape, sv, ss, m.requests, m.positions, m.starts, m.query_start_loc, m.state_rows, x.output,
        tokens, m.starts.numel(), sv.shape[0], sv.stride(0), sv.stride(1), ss.stride(0), ss.stride(1),
        v.stride(0), s.stride(0), x.ape.stride(0), x.output.stride(0), head, x.ratio, x.ratio == 4, 32,
        enable_fp_fusion=False,
    )


def launch_commit(x, *, extra_requests=0):
    m, v, s, sv, ss = x.metadata, x.values, x.scores, x.state_values, x.state_scores
    tokens, width = v.shape
    requests, extent = x.counts.numel(), sv.shape[1]
    grid = (requests + extra_requests, min(extent, tokens), triton.cdiv(width, 256))
    return gc._commit[grid](
        v, s, sv, ss, m.starts, m.query_start_loc, x.counts, m.state_rows, tokens, requests, sv.shape[0],
        sv.stride(0), sv.stride(1), ss.stride(0), ss.stride(1), v.stride(0), s.stride(0), width, extent, 256,
    )


def pool_case(device, ratio, *, shared=False, exact=False, head=35):
    """Two emissions, each with two local rows. Only one has a full preceding C4 group."""
    x = operands(device, tokens=6, ratio=ratio, head=head)
    tokens, width = x.values.shape
    slots, extent, _ = x.state_values.shape
    generator = torch.Generator(device=device).manual_seed(457)

    def padded(shape, pad):
        *outer, rows = shape
        storage = torch.full((*outer, rows + 1, width + pad), float("nan"), device=device)
        return storage[..., :rows, 1:1 + width]

    if shared:
        projected = torch.full((tokens, 2 * width + 7), float("nan"), device=device)
        x.values, x.scores = projected[:, 2:2 + width], projected[:, 2 + width:2 + 2 * width]
    else:
        x.values, x.scores = padded((tokens,), 3), padded((tokens,), 7)
    x.state_values, x.state_scores = padded((slots, extent), 5), padded((slots, extent), 11)
    x.ape = padded((ratio,), 13)
    for t in (x.values, x.state_values, x.scores, x.state_scores, x.ape):
        if exact:
            # Integer sums and logits whose shifted exponentials are exactly zero or one.
            t.random_(0, 5, generator=generator)
            if t is not x.values and t is not x.state_values:
                t.mul_(256)
        else:
            t.normal_(generator=generator)
    output = torch.full((tokens + 2, head + 9), -71.0, device=device)
    x.output = output[1:-1, 3:3 + head]
    first, second = 3 * ratio - 2, ratio - 2
    m = x.metadata
    m.starts.copy_(torch.tensor([first, second]))
    m.query_start_loc.copy_(torch.tensor([0, 3, 6]))
    m.state_rows.copy_(torch.tensor([2, 1]))
    m.requests.copy_(torch.tensor([0, 0, 0, 1, 1, 1]))
    m.positions.copy_(torch.tensor([first, first + 1, first + 2, second, second + 1, -1]))
    expected = output.clone()
    result = expected[1:-1, 3:3 + head].zero_()
    for token, slot, end, begin in ((1, 2, 3 * ratio, 0), (4, 1, ratio, 3)):
        positions = torch.arange(max(0, end - extent), end, device=device)
        ring = positions[:-2] % extent
        values = torch.cat((x.state_values[slot, ring], x.values[begin:begin + 2]))
        logits = torch.cat((x.state_scores[slot, ring], x.scores[begin:begin + 2])) + x.ape[positions % ratio]
        if ratio == 4:
            values = torch.cat((values[:-4, :head], values[-4:, head:]))
            logits = torch.cat((logits[:-4, :head], logits[-4:, head:]))
        weights = (logits - logits.amax(0)).exp()
        result[token] = (values * weights).sum(0) / weights.sum(0)
    return x, output, expected


def missing_local_case(device, history):
    x = operands(device, tokens=1, requests=1)
    x.metadata.requests.zero_()
    x.metadata.positions.fill_(3)
    x.metadata.starts.fill_(history)
    x.metadata.query_start_loc.fill_(1)  # No local row is in bounds.
    x.metadata.state_rows.fill_(1)
    x.state_values.fill_(-99)
    x.state_values[1, :3] = torch.tensor([2., 4., 6.], device=device)[:, None]
    x.state_scores.zero_()
    x.ape.zero_()
    x.ape[3].fill_(100)
    x.output.fill_(float("nan"))
    return x


def int64_boundary_case(device):
    limit = (1 << 63) - 1
    x = operands(device, tokens=4)
    m = x.metadata
    m.requests.copy_(torch.tensor([0, 0, 1, 1]))
    m.positions.copy_(torch.tensor([-1, 0, limit, limit - 1]))
    m.starts.copy_(torch.tensor([-1, limit]))
    m.query_start_loc.copy_(torch.tensor([0, 2, 4]))
    m.state_rows.copy_(torch.tensor([1, 2]))
    x.counts.fill_(2)
    x.values.copy_(torch.tensor([2., 4., 8., 16.], device=device)[:, None])
    x.scores.fill_(1)
    x.ape.zero_()
    x.state_values.zero_()
    x.state_scores.fill_(1)
    x.output.fill_(float("nan"))
    expected = torch.zeros_like(x.output)
    expected[2] = 1  # Seven history rows and one local row with equal weights.
    state = torch.zeros_like(x.state_values)
    state[1, 0] = 4  # Negative start, but the second row is valid.
    state[2, 7] = 8  # The next row would overflow int64.
    return x, expected, state


def int64_wrap_and_negative_begin_case(device):
    """Signed int64 delta/sum wraparound and negative begins stay masked out."""
    int64_max = (1 << 63) - 1
    int64_min = -(1 << 63)
    x = operands(device, tokens=10, requests=4, ratio=4)
    m = x.metadata
    m.requests.copy_(torch.tensor([0, 1, 2, 3, 0, 0, 0, 0, 0, 0]))
    m.positions.copy_(torch.tensor([int64_max, int64_max, 3, int64_max, -1, -1, -1, -1, -1, -1]))
    m.starts.copy_(torch.tensor([int64_min, int64_min, 0, 0]))
    m.query_start_loc.copy_(torch.tensor([1, 8, -1, 1, 10]))
    m.state_rows.copy_(torch.tensor([1, 2, 1, 2]))
    x.counts.copy_(torch.tensor([1, 1, 2, 0]))
    x.values.fill_(float("nan"))
    x.scores.fill_(1.0)
    x.ape.fill_(1.0)
    x.state_values.fill_(-19.0)
    x.state_scores.fill_(-19.0)
    x.output.fill_(float("nan"))
    expected_output = torch.zeros_like(x.output)
    expected_state = x.state_values.clone()
    return x, expected_output, expected_state


def shared_backing_commit_case(device, *, heads=3, dtype=torch.bfloat16, width=270, extent=5):
    """Commit state_values and state_scores sliced from one shared backing allocation."""
    tokens, slots = 19, 4
    x = operands(device, tokens=tokens, requests=4, ratio=8, head=width)
    starts, begins, counts, rows = [2**31 - 2, 9, 4, 27], [0, 9, 14, 18, tokens], [8, 3, 4], [1, 3, 0, 2]
    x.metadata.starts.copy_(torch.tensor(starts))
    x.metadata.query_start_loc.copy_(torch.tensor(begins))
    x.metadata.state_rows.copy_(torch.tensor(rows))
    x.counts = torch.tensor(counts, device=device, dtype=torch.int32)
    backing = torch.full((slots + 2, 2 * (extent + 1), width + 4), -99.0, device=device, dtype=dtype)
    wanted = backing.clone()
    for index, (name, pad, row_offset) in enumerate((("values", 3, 0), ("scores", 9, extent + 1))):
        source = torch.full((tokens, width + pad), float("nan"), dtype=dtype, device=device)[:, 1:1 + width]
        source.copy_((torch.arange(tokens * width, device=device).view(tokens, width) % 113) - 50 * index)
        state = backing[1:-1, row_offset:row_offset + extent, 2:2 + width]
        if heads:
            state = state.view(slots, extent, heads, width // heads)
        setattr(x, name, source)
        setattr(x, "state_" + name, state)
        for request, count in enumerate(counts):
            if rows[request] > 0:
                for offset in range(count):
                    row = (starts[request] + offset) % extent
                    wanted[1 + rows[request], row_offset + row, 2:2 + width] = source[begins[request] + offset]
    return x, backing, wanted


def commit_case(device, *, heads, dtype=torch.float32, width=270, extent=5):
    """Accepted prefixes end inside padded requests and wrap the ring independently."""
    tokens, slots = 19, 4
    x = operands(device, tokens=tokens, requests=4, ratio=8, head=width)
    starts, begins, counts, rows = [2**31 - 2, 9, 4, 27], [0, 9, 14, 18, tokens], [8, 3, 4], [1, 3, 0, 2]
    x.metadata.starts.copy_(torch.tensor(starts))
    x.metadata.query_start_loc.copy_(torch.tensor(begins))
    x.metadata.state_rows.copy_(torch.tensor(rows))
    x.counts = torch.tensor(counts, device=device, dtype=torch.int32)
    actual, expected = [], []
    for index, (name, pad) in enumerate((("values", 3), ("scores", 9))):
        source = torch.full((tokens, width + pad), float("nan"), dtype=dtype, device=device)[:, 1:1 + width]
        source.copy_((torch.arange(tokens * width, device=device).view(tokens, width) % 113) - 50 * index)
        backing = torch.full((slots + 2, extent + index + 1, width + pad + 2), -99.0, device=device, dtype=dtype)
        state = backing[1:-1, :extent, 2:2 + width]
        if heads:
            state = state.view(slots, extent, heads, width // heads)
        setattr(x, name, source)
        setattr(x, "state_" + name, state)
        wanted = backing.clone()
        for request, count in enumerate(counts):
            if rows[request] > 0:
                for offset in range(count):
                    row = (starts[request] + offset) % extent
                    wanted[1 + rows[request], row, 2:2 + width] = source[begins[request] + offset]
        actual.append(backing)
        expected.append(wanted)
    return x, actual, expected


def guard_case(device):
    """Out-of-range metadata points into guards rather than unallocated memory."""
    slots, width, extent = 3, 16, 8
    states = [0, -1, slots, slots + 100, 1, 1, 1, 1, 1, 1]
    requests = len(states)
    tokens = requests + 2
    x = operands(device, tokens=tokens, requests=requests)
    m = x.metadata

    def vector(data):
        return torch.tensor([1, *data, 1], device=device, dtype=torch.int64)[1:-1]

    m.requests = vector([-1, requests, *range(requests)])
    m.positions = vector([3] * tokens)
    m.starts = vector([0, 0, 0, 0, -5, -4, 0, 0, 0, 0])
    m.state_rows = vector(states)
    m.query_start_loc = vector([0, 0, 0, 0, 0, 0, -4, tokens, 0, 0, tokens])
    x.counts = vector([1, 1, 1, 1, 1, 1, 1, 2, 0, tokens + 1])
    x.ape.zero_()
    x.values, x.scores = (torch.full((tokens + 20, width), float("nan"), device=device)[5:5 + tokens]
                          for _ in range(2))
    x.values.fill_(8.0)
    x.scores.zero_()
    # The last two requests have no emitted group. Counts are only used by commit.
    m.positions[-2:] = -1
    states = [torch.full((slots + 104, extent, width), -19.0, device=device) for _ in range(2)]
    x.state_values, x.state_scores = (state[2:2 + slots] for state in states)
    output = torch.full((tokens + 2, 14), -71.0, device=device)
    x.output = output[1:-1, 3:11]
    expected = output.clone()
    expected[1:-1, 3:11].zero_()
    # Negative starts still permit pooling non-negative positions from valid local rows.
    expected[7:9, 3:11] = 8
    return x, states, output, expected


def _watch_accesses(monkeypatch, reads, writes):
    # Check active lanes before the interpreter dereferences them, including metadata loads.
    def addresses(tensors):
        result = set()
        for t in tensors:
            base, item, strides = t.data_ptr(), t.element_size(), t.stride()
            for index in itertools.product(*(range(n) for n in t.shape)):
                result.add(base + item * sum(i * s for i, s in zip(index, strides)))
        return result

    readable, writable = addresses(reads), addresses(writes)
    load, store = interpreter_builder.create_masked_load, interpreter_builder.create_masked_store

    def checked_load(ptrs, mask, *args, **kwargs):
        assert readable.issuperset(ptrs.data[mask.data.astype(bool)].tolist())
        return load(ptrs, mask, *args, **kwargs)

    def checked_store(ptrs, value, mask, *args, **kwargs):
        assert writable.issuperset(ptrs.data[mask.data.astype(bool)].tolist())
        return store(ptrs, value, mask, *args, **kwargs)

    monkeypatch.setattr(interpreter_builder, "create_masked_load", checked_load)
    monkeypatch.setattr(interpreter_builder, "create_masked_store", checked_store)


if os.environ.get("TRITON_INTERPRET") != "1":
    def test_interpreted_kernels():
        # Triton selects the implementation of its reduction helpers at import time.
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", __file__, "-k", "interpreted"],
            env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True, timeout=90,
        )
else:
    @pytest.mark.parametrize("ratio", [4, 8, 128])
    @pytest.mark.parametrize("exact,shared", [(True, False), (False, False), (False, True)])
    def test_interpreted_pool(ratio, exact, shared):
        x, output, expected = pool_case("cpu", ratio, shared=shared, exact=exact)
        before = (x.state_values.clone(), x.state_scores.clone())
        launch_pool(x)
        if exact:
            assert torch.equal(output, expected)
        else:
            torch.testing.assert_close(output, expected, rtol=2e-6, atol=5e-7)
        torch.testing.assert_close((x.state_values, x.state_scores), before, rtol=0, atol=0)

    @pytest.mark.parametrize("history,expected", [(3, 4.0), (0, 0.0)])
    def test_interpreted_missing_local_rows(history, expected):
        x = missing_local_case("cpu", history)
        launch_pool(x)
        assert (x.output == expected).all()

    def test_interpreted_int64_boundary():
        x, expected, state = int64_boundary_case("cpu")
        launch_pool(x)
        assert torch.equal(x.output, expected)
        launch_commit(x)
        assert torch.equal(x.state_values, state)

    def test_interpreted_int64_wrap_and_negative_begin():
        x, expected_output, expected_state = int64_wrap_and_negative_begin_case("cpu")
        launch_pool(x)
        assert torch.equal(x.output, expected_output)
        launch_commit(x)
        assert torch.equal(x.state_values, expected_state)
        assert torch.equal(x.state_scores, expected_state)

    def test_interpreted_fp32_gate_addition():
        x = operands("cpu", tokens=4, requests=1)
        rows = torch.arange(4, dtype=torch.float32)
        x.values = rows[:, None].expand(4, 16).half()
        x.scores = x.values.bfloat16()
        # Adding the bias in BF16 would erase all differences between these logits.
        x.ape = x.ape.fill_(2048).bfloat16()
        x.metadata.requests.zero_()
        x.metadata.positions.copy_(rows)
        x.metadata.starts.zero_()
        x.metadata.query_start_loc.zero_()
        x.metadata.state_rows.fill_(1)
        launch_pool(x)
        expected = torch.zeros_like(x.output)
        expected[-1] = rows @ rows.softmax(0)
        torch.testing.assert_close(x.output, expected, rtol=1e-6, atol=0)

    @pytest.mark.parametrize("heads,dtype", [(None, torch.float32), (3, torch.bfloat16), (1, torch.float16)])
    def test_interpreted_commit(heads, dtype):
        x, actual, expected = commit_case("cpu", heads=heads, dtype=dtype)
        launch_commit(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_interpreted_pool_index_guards(monkeypatch):
        x, states, output, expected = guard_case("cpu")
        reads = [x.values, x.scores, x.ape, x.state_values, x.state_scores, *vars(x.metadata).values()]
        _watch_accesses(monkeypatch, reads, [x.output])
        launch_pool(x)
        assert torch.equal(output, expected)
        assert all((state == -19).all() for state in states)
        # One local value is in range, three are missing. Missing lanes do not fall back to history.
        x.metadata.query_start_loc[7] = len(x.values) - 1
        expected[10, 3:11] = 8
        launch_pool(x)
        assert torch.equal(output, expected)

    def test_interpreted_commit_index_guards(monkeypatch):
        x, states, _, _ = guard_case("cpu")
        m = x.metadata
        _watch_accesses(monkeypatch, [x.values, x.scores, m.starts, m.query_start_loc, x.counts, m.state_rows], [])
        launch_commit(x, extra_requests=1)
        assert all((state == -19).all() for state in states)
