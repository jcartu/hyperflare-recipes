# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared route contracts and numerical checks with the Triton CPU interpreter."""

import contextlib
import os

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction, TensorHandle, interpreter_builder

from ignition.preparation import triton as prepared_triton
from ignition.preparation.tensor_metadata import NumericStorage
from hyperflare_recipes.components import route_finalizer as rf


FINALIZERS = (rf.PreparedRouteFinalizer, rf.PreparedPerExpertRouteFinalizer)
EXPERTS = 4
EPS = 1e-8


def operands(finalizer, shape=(5, 4, 7), *, experts=EXPERTS, device="cpu"):
    tokens, top_k, hidden = shape
    if finalizer is rf.PreparedRouteFinalizer:
        norm = torch.empty(hidden, dtype=torch.bfloat16, device=device)
    else:
        norm = torch.empty((experts, hidden), dtype=torch.float32, device=device)
    return [
        torch.empty(shape, dtype=torch.bfloat16, device=device), norm,
        torch.empty((tokens, top_k), dtype=torch.float32, device=device),
        torch.empty((tokens, top_k), dtype=torch.int32, device=device),
        torch.empty(1, dtype=torch.int32, device=device),
        torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
    ]


@pytest.fixture
def cpu_preparation(monkeypatch):
    # Keep Ignition's prepared call and runtime launch paths, replacing only GPU compilation.
    def warmup(kernel, args, grid, **options):
        return InterpretedFunction(kernel.fn)

    monkeypatch.setattr(prepared_triton, "warmup_triton", warmup)


@pytest.fixture
def interpret(cpu_preparation, monkeypatch):
    # In a JIT process the standard reductions are JITFunction objects. Execute their
    # Python bodies and expose their core namespace to the interpreter's scoped patches.
    monkeypatch.setattr(tl, "sum", tl.sum.fn)
    monkeypatch.setattr(tl, "min", tl.min.fn)
    monkeypatch.setattr(rf, "core", tl.core, raising=False)


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("shape", [(0, 4, 7), (5, 0, 7), (5, 4, 0), (2**31, 1, 1)])
def test_invalid_route_geometry(cpu_preparation, finalizer, shape):
    with pytest.raises(ValueError):
        finalizer(*operands(finalizer, shape, device="meta"), eps=EPS, num_experts=EXPERTS)


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_routes_require_token_slot_and_hidden_dimensions(cpu_preparation, finalizer):
    args = operands(finalizer)
    with pytest.raises(ValueError):
        finalizer(args[0].flatten(0, 1), *args[1:], eps=EPS, num_experts=EXPERTS)


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("experts", [0, -1, True, 4.0, 2**31])
def test_invalid_expert_count(cpu_preparation, finalizer, experts):
    args = operands(finalizer, experts=2**31 if experts == 2**31 else EXPERTS, device="meta")
    with pytest.raises(ValueError):
        finalizer(*args, eps=EPS, num_experts=experts)


def test_inferred_expert_count_must_fit_int32(cpu_preparation):
    finalizer = rf.PreparedPerExpertRouteFinalizer
    with pytest.raises(ValueError):
        finalizer(*operands(finalizer, experts=2**31, device="meta"), eps=EPS)


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("eps", [True, "1", 0, -1.0, 1e-40, 1e-50, 1e40, 10**400, float("nan"), float("inf"), -float("inf")])
def test_invalid_eps(cpu_preparation, finalizer, eps):
    with pytest.raises(ValueError):
        finalizer(*operands(finalizer), eps=eps, num_experts=EXPERTS)


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_grid_expert_and_tile_limits(cpu_preparation, finalizer):
    limit = 2**31 - 1
    args = operands(finalizer, (limit, 1, 1), experts=limit, device="meta")
    op = finalizer(*args, eps=EPS, num_experts=limit)
    assert op.kernel.grid == (limit, 1, 1)
    assert op.kernel.args[8] == limit

    # Only the centered kernel materializes all slots in the same Triton block.
    top_k, width = (4, 2**18) if finalizer is rf.PreparedRouteFinalizer else (3, 2**20)
    args = operands(finalizer, (1, top_k, width - 1), device="meta")
    op = finalizer(*args, eps=EPS, num_experts=EXPERTS)
    assert op.kernel.args[6:] == (width - 1, top_k, EXPERTS, EPS, width)
    with pytest.raises(ValueError):
        finalizer(*operands(finalizer, (1, top_k, width + 1), device="meta"), eps=EPS, num_experts=EXPERTS)


def test_centered_gain_requires_power_of_two_slots(cpu_preparation):
    with pytest.raises(ValueError):
        rf.PreparedRouteFinalizer(*operands(rf.PreparedRouteFinalizer, (1, 3, 7)), eps=EPS, num_experts=EXPERTS)


# A one-element count is contiguous for every stride.
INVALID_LAYOUTS = [(index, fault) for index in range(6) for fault in ("shape", "dtype", "device", "stride")
                   if (index, fault) != (4, "stride")]


def invalid_view(tensor, fault):
    if fault == "dtype":
        return torch.empty_like(tensor, dtype=torch.float16)
    if fault == "device":
        return torch.empty_like(tensor, device="cpu" if tensor.is_cuda else "meta")
    if fault == "stride":
        return tensor.new_empty((*tensor.shape, 2))[..., 0]
    return tensor.new_empty((*tensor.shape[:-1], tensor.shape[-1] + 1))


def invalid_runtime_operands(args):
    for index, fault in INVALID_LAYOUTS:
        if index in (0, 2, 3, 4):
            invalid = args.copy()
            invalid[index] = invalid_view(args[index], fault)
            yield (invalid[0], *invalid[2:5])


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("index,fault", INVALID_LAYOUTS)
def test_preparation_rejects_incompatible_tensor(cpu_preparation, finalizer, index, fault):
    args = operands(finalizer)
    args[index] = invalid_view(args[index], fault)
    with NumericStorage() as numeric, pytest.raises(ValueError):
        finalizer(*args, eps=EPS, num_experts=EXPERTS)
    assert numeric.ranges() == []


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("index", range(5), ids=("routes", "norm", "weights", "ids", "count"))
def test_output_may_abut_but_not_overlap_inputs(cpu_preparation, finalizer, index):
    args = operands(finalizer)
    source, output = args[index], args[-1]
    end = 4 + source.nbytes
    storage = torch.empty(end + output.nbytes, dtype=torch.uint8)
    args[index] = storage[4:end].view(source.dtype).view_as(source)
    args[-1] = storage[end:].view(output.dtype).view_as(output)
    assert finalizer(*args, eps=EPS, num_experts=EXPERTS).output is args[-1]
    args[-1] = storage[end - 2:-2].view(output.dtype).view_as(output)
    with pytest.raises(ValueError, match="overlap"):
        finalizer(*args, eps=EPS, num_experts=EXPERTS)
    # Also check output placed before input (abutting passes, overlapping raises).
    out_start = 4 + ((-output.nbytes) % 4)
    out_end = out_start + output.nbytes
    step = source.element_size()
    storage2 = torch.empty(out_end + source.nbytes, dtype=torch.uint8)
    args[-1] = storage2[out_start:out_end].view(output.dtype).view_as(output)
    args[index] = storage2[out_end:].view(source.dtype).view_as(source)
    assert finalizer(*args, eps=EPS, num_experts=EXPERTS).output is args[-1]
    args[index] = storage2[out_end - step:-step].view(source.dtype).view_as(source)
    with pytest.raises(ValueError, match="overlap"):
        finalizer(*args, eps=EPS, num_experts=EXPERTS)


def test_empty_and_meta_storage_have_no_live_bytes():
    data = torch.empty(6)
    meta = torch.empty_like(data, device="meta")
    assert not rf._overlaps(data, data[2:2])
    assert not rf._overlaps(data[:0], data)
    assert not rf._overlaps(data, meta)
    assert not rf._overlaps(meta, meta)


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_binding_and_functional_lifetime(cpu_preparation, finalizer):
    args = operands(finalizer)
    norm = args[1]
    with NumericStorage() as numeric:
        op = finalizer(*args, eps=1, num_experts=EXPERTS)
    assert numeric.ranges() == [(norm.data_ptr(), norm.data_ptr() + norm.nbytes)]
    assert op.kernel.grid == (5, 1, 1)
    assert op.kernel.options == {"num_warps": 8, "enable_fp_fusion": False}
    assert op.kernel.args[:6] == tuple(args)
    assert op.kernel.args[6:] == (7, 4, EXPERTS, 1.0, 8)
    assert type(op.kernel.args[9]) is float
    assert op.functional().functional() is op
    assert op.output is None
    assert op.kernel.args[:6] == (None, norm, None, None, None, None)
    with pytest.raises(ValueError, match="functional (per-expert )?route finalizer requires runtime route operands"):
        op()


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_invalid_runtime_operands_fail_before_allocation(cpu_preparation, finalizer, monkeypatch):
    args = operands(finalizer)
    op = finalizer(*args, eps=EPS, num_experts=EXPERTS)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid operands reached output allocation or launch")

    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(rf, "launch_triton", unexpected)
    for functional in (False, True):
        if functional:
            op.functional()
        for runtime in invalid_runtime_operands(args):
            for invoke in (op.run, op):
                with pytest.raises(ValueError):
                    invoke(*runtime)
        runtime = [args[0], *args[2:5]]
        for missing in range(4):
            partial = runtime.copy()
            partial[missing] = None
            with pytest.raises(TypeError, match="either no arguments or all four runtime operands"):
                op(*partial)
            with pytest.raises(ValueError):
                op.run(*partial)


def test_launch_device_context_distinguishes_fake_and_dynamo(monkeypatch):
    with FakeTensorMode():
        tensor = torch.empty(1, device="cuda:2")
    assert isinstance(rf._launch_device_context(torch.empty(1)), contextlib.nullcontext)
    assert isinstance(rf._launch_device_context(tensor), contextlib.nullcontext)
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    assert rf._launch_device_context(tensor).idx == 2


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_fake_trace_keeps_bound_and_functional_launches(cpu_preparation, finalizer, device):
    with FakeTensorMode():
        args = operands(finalizer, device=device)
        op = finalizer(*args, eps=EPS, num_experts=EXPERTS)
        bound = make_fx(lambda: op())()
        op.functional()

        def forward(routes, weights, ids, count):
            return op.run(routes, weights, ids, count)

        functional = make_fx(forward)(args[0], *args[2:5])

    def destination(module):
        launch, = (n for n in module.graph.nodes if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation)
        return launch.kwargs["kwargs"]["output"]

    assert getattr(bound, destination(bound).target) is args[-1]
    result = destination(functional).meta["val"]
    assert result.device == torch.device(device) and result.shape == (5, 7)


def route_reference(routes, norm, weights, ids, valid_tokens, *, eps=EPS):
    """Apply centered gain before RMSNorm or per-expert scale after RMSNorm."""
    centered = norm.ndim == 1
    x = routes.float()
    if centered:
        x = (x * (1.0 + norm.float()).bfloat16()).bfloat16().float()
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    if not centered:
        normalized *= norm[ids.clamp(0, EXPERTS - 1).long()]
    weighted = normalized.bfloat16().float() * weights[..., None]
    active = torch.arange(routes.shape[0], device=routes.device) < valid_tokens.reshape(())
    live = active[:, None] & (ids >= 0) & (ids < EXPERTS)
    weighted.masked_fill_(~live[..., None], 0.0)
    total = torch.zeros_like(x[:, 0])
    if centered:
        values = weighted.bfloat16().float()
        for expert in range(EXPERTS):
            group = torch.where((ids == expert)[..., None], values, 0.0)
            total = (total + group.sum(dim=1)).bfloat16().float()
    else:
        for slot in weighted.unbind(dim=1):
            total += slot
    return total.bfloat16()


def exact_routes(finalizer, valid):
    # Unit RMS and dyadic factors give identical BF16 casts with interpreter truncation
    # and hardware rounding. Adding two 1s separately to 256 loses both in BF16.
    routes, norm, weights, ids, count, output = operands(finalizer)
    ids.copy_(torch.tensor([[1, 0, 1, 2], [3, 0, 2, 1], [-1, 3, 4, 0],
                            [-2**31, 4, -1, 2**31 - 1], [0, 1, 2, 3]]))
    weights.copy_(torch.tensor([[1, 256, 1, -256], [1, 256, 0, -256], [.5, 1, 2, .25],
                                [1, 1, 1, 1], [1, .5, .25, .125]]))
    routes[:] = torch.tensor([1, -1, 2, 0, -1, 0, 0])
    routes[2, 1] *= -2
    scale = torch.tensor([.5, 1, 2, 1, 4, .5, .25])
    if norm.ndim == 1:
        norm.copy_(scale - 1)
        routes.div_(scale)
    else:
        norm.copy_(torch.tensor([1, .5, 1, 2])[:, None] * scale)
    invalid = (ids < 0) | (ids >= EXPERTS)
    routes[invalid] = float("nan")
    weights[invalid] = float("inf")
    count.fill_(valid)
    routes[max(0, valid):] = float("inf")
    weights[max(0, valid):] = float("nan")
    output.fill_(float("nan"))
    return routes, norm, weights, ids, count, output


@pytest.mark.parametrize("finalizer", FINALIZERS)
@pytest.mark.parametrize("valid", [-2**31, 0, 3, 5, 2**31 - 1])
def test_interpreted_route_bounds_and_parity(interpret, monkeypatch, finalizer, valid):
    routes, norm, weights, ids, count, output = exact_routes(finalizer, valid)
    expected = route_reference(routes, norm, weights, ids, count)
    storage = torch.full((output.numel() + 16,), -17.0, dtype=output.dtype)
    output = storage[8:-8].view_as(output)
    op = finalizer(routes, norm, weights, ids, count, output, eps=EPS, num_experts=EXPERTS)
    # Masking a loaded NaN out of the result is not enough: inactive storage may be unreadable.
    reads = set()
    load = interpreter_builder.create_masked_load

    def observe(ptrs, mask, *args):
        reads.update(ptrs.data[mask.data].tolist())
        return load(ptrs, mask, *args)

    monkeypatch.setattr(interpreter_builder, "create_masked_load", observe)
    assert op() is output
    assert torch.equal(output, expected)
    assert (storage[:8] == -17).all() and (storage[-8:] == -17).all()
    assert count.data_ptr() in reads
    for token, row in enumerate(ids.tolist()):
        for slot, expert in enumerate(row):
            live = token < valid and 0 <= expert < EXPERTS
            assert (ids[token, slot].data_ptr() in reads) == (token < valid)
            assert (weights[token, slot].data_ptr() in reads) == live
            assert (routes[token, slot].data_ptr() in reads) == live
    if valid <= 0:
        assert reads == {count.data_ptr()}


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_interpreted_offsets_beyond_int32(interpret, monkeypatch, finalizer):
    # Map a few rows at a large logical token index without allocating the preceding rows.
    first = 2**30
    args = exact_routes(finalizer, 2**31 - 1)
    op = finalizer(*args, eps=EPS, num_experts=EXPERTS)
    program_id = interpreter_builder.create_get_program_id
    load = interpreter_builder.create_masked_load
    store = interpreter_builder.create_masked_store

    def high_program(axis):
        token = program_id(axis)
        token.data += first
        return token

    def translate(ptrs, mask):
        live = ptrs.data[mask.data]
        if not live.size:
            return ptrs
        for index, tensor in enumerate(args):
            delta = 0 if index in (1, 4) else first * tensor.stride(0) * tensor.element_size()
            start = tensor.data_ptr() + delta
            if start <= live.min() and live.max() < start + tensor.nbytes:
                return TensorHandle(ptrs.data - delta, ptrs.dtype)
        pytest.fail("route pointer outside its logical row range")

    def read(ptrs, mask, *rest):
        return load(translate(ptrs, mask), mask, *rest)

    def write(ptrs, values, mask, *rest):
        return store(translate(ptrs, mask), values, mask, *rest)

    monkeypatch.setattr(interpreter_builder, "create_get_program_id", high_program)
    monkeypatch.setattr(interpreter_builder, "create_masked_load", read)
    monkeypatch.setattr(interpreter_builder, "create_masked_store", write)
    assert torch.equal(op(), route_reference(*args[:5]))


@pytest.mark.parametrize("finalizer", FINALIZERS)
def test_interpreted_runtime_rebinds_without_mutating_bound_operands(interpret, finalizer):
    args = exact_routes(finalizer, 3)
    op = finalizer(*args, eps=EPS, num_experts=EXPERTS)
    original = route_reference(*args[:5])
    runtime = exact_routes(finalizer, 6)
    expected = route_reference(*runtime[:5])
    name = "num_valid_tokens" if finalizer is rf.PreparedRouteFinalizer else "valid_tokens"
    kwargs = {name: runtime[4].reshape(())}
    for invoke in (op.run, op):
        result = invoke(runtime[0], runtime[2], runtime[3], **kwargs)
        assert torch.equal(result, expected)
        assert result is not args[-1]
    assert torch.equal(op(), original)
    op.functional().functional()
    out_run = op.run(runtime[0], *runtime[2:5])
    out_call = op(runtime[0], *runtime[2:5])
    assert torch.equal(out_run, expected) and torch.equal(out_call, expected)
    assert out_run.data_ptr() != out_call.data_ptr()
    assert torch.equal(args[-1], original)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="requires the Triton JIT compiler")
@pytest.mark.parametrize("kernel,top_k", [(rf._normalize_weight_sum, 4), (rf._per_expert_norm_weight_sum, 3)])
def test_sm120_route_kernel_compilation(kernel, top_k):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    norm = {"gain": "*bf16"} if kernel is rf._normalize_weight_sum else {"scales": "*fp32"}
    signature = {"routes": "*bf16", **norm, "weights": "*fp32", "ids": "*i32",
                 "valid_tokens": "*i32", "output": "*bf16"}
    constants = {"HIDDEN": 96, "TOP_K": top_k, "EXPERTS": EXPERTS, "EPS": EPS, "BLOCK": 128}
    compiled = triton_compile(ASTSource(fn=kernel, signature=signature, constexprs=constants),
                              target=GPUTarget("cuda", 120, 32),
                              options={"num_warps": 8, "enable_fp_fusion": False})
    assert compiled.asm["cubin"]
    assert "st.global" in compiled.asm["ptx"]
