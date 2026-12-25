# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts, fake CUDA launches and offline compilation for Ergo residual normalization."""

import contextlib
import os

import pytest
import torch
import triton.language as tl
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import ergo_residual_norm as norm


_VECTORS = ("post_weight", "branch_coef", "residual_coef", "next_weight")
_OUTPUTS = ("residual_out", "next_input", "x_fp8", "x_sf", "shared_sf")


def _vectors(hidden, device):
    return {name: torch.empty(hidden, dtype=torch.float32, device=device) for name in _VECTORS}


def _inputs(rows=3, hidden=256, *, device="cuda:0", shared=False, encoded=False):
    args = _vectors(hidden, device)
    args["branch"] = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    args["residual"] = torch.empty((rows, hidden), dtype=torch.float32, device=device)
    if shared:
        args["shared"] = torch.empty_like(args["branch"])
        args["shared_scale"] = torch.empty_like(args["post_weight"])
    if encoded:
        args["x_fp8"] = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        args["x_sf"] = torch.empty((rows, hidden // 128), dtype=torch.int32, device=device)
    return args


def test_residual_coefficients_preserve_unit_norm_and_small_positive_tail():
    s = torch.tensor([-100, -1, 0, 0.999, 1.0, 10, 50, 100], dtype=torch.float64)
    branch, residual = norm.precompute_residual_coefficients(s)
    for value in (branch, residual):
        assert value.dtype == torch.float32 and value.is_contiguous()
        assert torch.isfinite(value).all()
    torch.testing.assert_close(branch.square() + residual.square(), torch.ones_like(branch),
                               atol=2 * torch.finfo(torch.float32).eps, rtol=0)
    torch.testing.assert_close(branch, s.sigmoid().float(), atol=1e-7, rtol=1e-6)
    # The double-precision complement retains the residual after sigmoid rounds to one.
    expected = ((-s).sigmoid() * (1 + s.sigmoid())).sqrt()
    torch.testing.assert_close(residual, expected.float(), atol=2e-23, rtol=1e-6)


@pytest.mark.parametrize("block_m", [1, 16, 32, 64, 128, 192, 240, 256])
def test_max_shared_sf_row_matches_every_prefix_of_kernel_writes(block_m):
    maximum = -1
    for row in range(260):
        block, offset = divmod(row, block_m)
        group, lane = divmod(offset, 128)
        transposed = (lane % 32) * 4 + lane // 32
        written = block * ((block_m + 127) // 128) * 128 + group * 128 + transposed
        maximum = max(maximum, written)
        assert norm._max_shared_sf_row(row + 1, block_m) == maximum


@pytest.mark.parametrize("eps", [0, -1, 1e-40, 1e40, pytest.param(10**400, id="huge-int"),
                                 float("nan"), float("inf"), True, None, "1e-5"])
def test_invalid_eps_rejected_at_preparation_and_launch(eps):
    with pytest.raises(ValueError, match="eps"):
        norm.PreparedErgoResidualNorm(**_vectors(256, "cpu"), eps=eps)
    with FakeTensorMode():
        for rows in (0, 2):
            with pytest.raises(ValueError, match="eps"):
                norm.ergo_residual_norm(**_inputs(rows), eps=eps)


@pytest.mark.parametrize("eps", [torch.finfo(torch.float32).tiny, 1, torch.finfo(torch.float32).max])
def test_empty_batch_validates_and_returns_typed_outputs(eps):
    with FakeTensorMode():
        args = _inputs(0, encoded=True)
        prepared = norm.PreparedErgoResidualNorm(**{key: args.pop(key) for key in _VECTORS}, eps=eps)
        assert type(prepared.eps) is float and prepared.eps == eps
        out, next_input = prepared(**args)
        assert out.shape == next_input.shape == (0, 256)
        assert out.device == next_input.device == args["branch"].device
        assert out.dtype == torch.float32 and next_input.dtype == torch.bfloat16
        out, returned = prepared(**args, residual_out=args["residual"], next_input=next_input)
        assert out is args["residual"] and returned is next_input


def test_empty_hidden_and_cpu_launch_rejected():
    with pytest.raises(ValueError, match="post_weight"):
        norm.PreparedErgoResidualNorm(**_vectors(0, "cpu"))
    for rows in (0, 3):
        with pytest.raises(ValueError, match="CUDA"):
            norm.ergo_residual_norm(**_inputs(rows, device="cpu"))


@pytest.mark.parametrize("name", [*_VECTORS, "shared_scale"])
def test_vector_contract_at_preparation_and_launch(name):
    with FakeTensorMode():
        args = _inputs(rows=0, shared=True)
        vectors = {key: args[key] for key in (*_VECTORS, "shared_scale")}
        for bad in (torch.empty(255, device="cuda:0"), torch.empty((1, 256), device="cuda:0"),
                    torch.empty(256, dtype=torch.bfloat16, device="cuda:0"),
                    torch.empty_strided((256,), (2,), device="cuda:0"), torch.empty(256, device="cuda:1")):
            with pytest.raises(ValueError):
                norm.PreparedErgoResidualNorm(**{**vectors, name: bad})
            with pytest.raises(ValueError, match=name):
                norm.ergo_residual_norm(**{**args, name: bad})


@pytest.mark.parametrize("rows,hidden", [(0, 0), (2, 0), (2**31, 1), (0, tl.core.TRITON_MAX_TENSOR_NUMEL + 1)])
def test_launch_geometry_limits(rows, hidden):
    with FakeTensorMode(), pytest.raises(ValueError, match="hidden|rows"):
        norm.ergo_residual_norm(**_inputs(rows, hidden))


@pytest.mark.parametrize("rows", [0, 3])
def test_matrix_contracts_precede_default_allocations(rows, monkeypatch):
    with FakeTensorMode():
        args = _inputs(rows, shared=True, encoded=True)
        args["residual_out"] = torch.empty_like(args["residual"])
        args["next_input"] = torch.empty_like(args["branch"])
        args["shared_sf"] = torch.empty((128, 2), dtype=torch.int32, device="cuda:0")
        args["shared_block_m"] = 128
        for name in ("branch", "residual", "shared", *_OUTPUTS):
            matrix = args[name]
            shape, dtype, device = matrix.shape, matrix.dtype, matrix.device
            invalid = [torch.empty(shape[0], dtype=dtype, device=device),
                       torch.empty((shape[0], shape[1] + 1), dtype=dtype, device=device),
                       torch.empty(shape, dtype=torch.int64, device=device),
                       torch.empty(shape, dtype=dtype, device="cuda:1")]
            if name not in ("x_sf", "shared_sf"):
                invalid.append(torch.empty_strided(shape, (512, 2), dtype=dtype, device=device))
            if rows > 1 and name in _OUTPUTS:
                invalid.append(torch.empty_strided(shape, (shape[1] - 1, 1), dtype=dtype, device=device))
            for bad in invalid:
                call = {**args, name: bad}
                call.pop("residual_out" if name == "next_input" else "next_input")
                with monkeypatch.context() as m:
                    m.setattr(torch, "empty", lambda *_a, **_kw: pytest.fail("allocated an invalid launch"))
                    with pytest.raises(ValueError, match="Ergo residual norm"):
                        norm.ergo_residual_norm(**call)


@pytest.mark.parametrize("rows", [0, 3])
def test_optional_tensors_are_not_silently_ignored(rows):
    with FakeTensorMode():
        args = _inputs(rows, shared=True, encoded=True)
        for name in ("shared", "shared_scale", "x_fp8", "x_sf"):
            with pytest.raises(ValueError, match="shared_scale|x_fp8 and x_sf"):
                norm.ergo_residual_norm(**{**args, name: None})
        with pytest.raises(ValueError, match="shared_sf"):
            norm.ergo_residual_norm(**_inputs(rows), shared_sf=args["x_sf"])
        for hidden in (64, 384):
            with pytest.raises(ValueError, match="128-aligned power-of-two"):
                norm.ergo_residual_norm(**_inputs(rows, hidden, encoded=True))
        for bad_rows in ((0, 1, rows - 1) if rows > 0 else ()):
            short_sf = torch.empty((bad_rows, 2), dtype=torch.int32, device="cuda:0")
            with pytest.raises(ValueError, match="shared_sf"):
                norm.ergo_residual_norm(**args, shared_sf=short_sf, shared_block_m=128)
        for block_m in (0, -1, True, 1.0, 2**31):
            with pytest.raises(ValueError, match="shared_block_m"):
                norm.ergo_residual_norm(**args, shared_sf=args["x_sf"], shared_block_m=block_m)


def test_undersized_shared_sf_rejected_in_fake_mode_and_shared_storage():
    with FakeTensorMode():
        args = _inputs(rows=17, hidden=256, encoded=True)
        backing = torch.empty((128, 2), dtype=torch.int32, device="cuda:0")
        for bad_rows in (0, 1, 16):
            with pytest.raises(ValueError, match="shared_sf"):
                norm.ergo_residual_norm(**args, shared_sf=backing[:bad_rows], shared_block_m=128)
        zero_args = _inputs(rows=0, hidden=256, encoded=True)
        residual_out, next_input = norm.ergo_residual_norm(**zero_args, shared_sf=backing[:0], shared_block_m=128)
        assert residual_out.shape == next_input.shape == (0, 256)
    backing_cpu = torch.empty((128, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="shared_sf"):
        norm._validate_shared_sf(backing_cpu[:1], 17, 2, 128, backing_cpu.device)
    with pytest.raises(ValueError, match="shared_sf"):
        norm._validate_shared_sf(backing_cpu[:16], 17, 2, 128, backing_cpu.device)


@pytest.mark.parametrize("column_major", [False, True])
def test_swizzled_storage_checks_last_element_including_view_offset(column_major):
    # Seventeen logical rows reach physical row 64. The view starts five words into storage.
    strides = (1, 65) if column_major else (2, 1)
    for size in (135, 134):
        scales = torch.empty(size, dtype=torch.int32).as_strided((17, 2), strides, 5)
        if size == 135:
            assert norm._validate_shared_sf(scales, 17, 2, 128, scales.device) == 64
        else:
            with pytest.raises(ValueError, match="shared_sf storage"):
                norm._validate_shared_sf(scales, 17, 2, 128, scales.device)


def test_scale_stride_collisions_use_physical_rows_and_both_axes():
    with FakeTensorMode():
        args = _inputs(rows=4, hidden=512, encoded=True)
        for name in ("x_sf", "shared_sf"):
            for strides in ((0, 1), (1, 0), (2, 3), (4, 6)):
                matrix = torch.empty_strided((4, 4), strides, dtype=torch.int32, device="cuda:0")
                with pytest.raises(ValueError, match=f"{name}.*overlap"):
                    norm.ergo_residual_norm(**{**args, name: matrix}, shared_block_m=128)
        # Each column fits the logical four rows but not the transposed rows up to 12.
        short_pitch = torch.empty_strided((4, 4), (1, 12), dtype=torch.int32, device="cuda:0")
        with pytest.raises(ValueError, match="shared_sf.*overlap"):
            norm.ergo_residual_norm(**args, shared_sf=short_pitch, shared_block_m=128)
        args["x_sf"] = torch.empty_strided((4, 4), (2, 5), dtype=torch.int32, device="cuda:0")
        out, next_input = norm.ergo_residual_norm(**args)
        assert out.shape == next_input.shape == (4, 512)


@pytest.mark.parametrize("name", _OUTPUTS)
def test_outputs_cannot_alias_inputs_or_each_other(name):
    with FakeTensorMode():
        args = _inputs(shared=True, encoded=True)
        args["residual_out"] = torch.empty_like(args["residual"])
        args["next_input"] = torch.empty_like(args["branch"])
        args["shared_sf"] = torch.empty((128, 2), dtype=torch.int32, device="cuda:0")
        backing = torch.empty(3 * 256 * 4, dtype=torch.uint8, device="cuda:0")
        for other in ("branch", "residual", "shared", "shared_scale", *_VECTORS, *_OUTPUTS[:_OUTPUTS.index(name)]):
            if (name, other) == ("residual_out", "residual"):
                continue
            call = args.copy()
            for key in (name, other):
                t = args[key]
                call[key] = backing.view(t.dtype)[:t.numel()].view(t.shape)
            with pytest.raises(ValueError, match=f"{name} overlaps {other}$"):
                norm.ergo_residual_norm(**call, shared_block_m=128)


def test_only_exact_residual_views_are_writable_in_place():
    with FakeTensorMode():
        args = _inputs()
        storage = torch.empty(3 * 260, device="cuda:0")
        residual = args["residual"] = storage.as_strided((3, 256), (260, 1))
        for out in (residual, residual.view_as(residual)):
            result, next_input = norm.ergo_residual_norm(**args, residual_out=out)
            assert result is out and next_input.shape == residual.shape
        for out in (storage.as_strided((3, 256), (260, 1), 1), storage.as_strided((3, 256), (256, 1))):
            with pytest.raises(ValueError, match="residual_out overlaps residual"):
                norm.ergo_residual_norm(**args, residual_out=out)


def test_shared_scale_overlap_extends_beyond_visible_slice_but_not_past_last_write():
    with FakeTensorMode():
        args = _inputs(rows=17, encoded=True)
        scales = torch.empty((128, 2), dtype=torch.int32, device="cuda:0")
        args["x_sf"] = scales[64:81]
        with pytest.raises(ValueError, match="shared_sf overlaps x_sf"):
            norm.ergo_residual_norm(**args, shared_sf=scales[:17], shared_block_m=128)
        args["x_sf"] = scales[65:82]
        result, _ = norm.ergo_residual_norm(**args, shared_sf=scales, shared_block_m=128)
        assert result.shape == (17, 256)


def test_device_context_selects_dynamo_before_fake_mode(monkeypatch):
    cpu = torch.empty(1)
    with FakeTensorMode():
        fake = torch.empty(1, device="cuda:1")
        devices = []

        def record(device):
            devices.append(device)
            return contextlib.nullcontext()

        monkeypatch.setattr(torch.cuda, "device", record)
        assert isinstance(norm._launch_device_context(cpu), contextlib.nullcontext)
        assert isinstance(norm._launch_device_context(fake), contextlib.nullcontext)
        assert not devices
        monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
        with norm._launch_device_context(cpu), norm._launch_device_context(fake):
            assert devices == [fake.device]


def _encoded_views(rows, hidden):
    # The activation and both column-major scale planes share one byte allocation.
    padded = 128
    cols = hidden // 128
    activation_bytes, scale_bytes = padded * hidden, padded * cols * 4
    buffer = torch.empty(activation_bytes + 2 * scale_bytes, dtype=torch.uint8, device="cuda:0")
    x, scales, shared = buffer.split((activation_bytes, scale_bytes, scale_bytes))
    return {
        "x_fp8": x.view(torch.float8_e4m3fn).view(padded, hidden)[:rows],
        "x_sf": scales.view(torch.int32).view(cols, padded).t()[:rows],
        "shared_sf": shared.view(torch.int32).view(cols, padded).t()[:rows],
        "shared_block_m": 128,
    }


@pytest.mark.parametrize("guard_cuda", [False, True])
@pytest.mark.parametrize("shared,encoded,shared_sf", [(False, False, False), (True, False, False),
                                                     (False, True, False), (False, True, True), (True, True, True)])
def test_fake_launch_and_fx_record_the_selected_kernel(monkeypatch, guard_cuda, shared, encoded, shared_sf):
    with FakeTensorMode():
        args = _inputs(rows=17, shared=shared, encoded=encoded and not shared_sf)
        if shared_sf:
            args.update(_encoded_views(17, 256))
        args["residual_out"] = args["residual"]
        if guard_cuda:
            monkeypatch.setattr(torch.cuda, "device", lambda *_: pytest.fail("fake launch entered a CUDA device"))

        def run(inputs):
            return norm.ergo_residual_norm(**inputs)

        residual, next_input = run(args)
        assert residual is args["residual"] and next_input.dtype == torch.bfloat16
        graph = make_fx(run, tracing_mode="fake")(args).graph
    launch, = (node for node in graph.nodes if node.target is torch.ops.higher_order.triton_kernel_wrapper_mutation)
    expected = norm._ergo_residual_norm_mxfp8_kernel if encoded else norm._ergo_residual_norm_kernel
    # PyTorch can store launch options in a single-config Triton autotuner.
    recorded = kernel_side_table.get_kernel(launch.kwargs["kernel_idx"])
    assert recorded is expected or recorded.fn is expected
    kwargs = {**kernel_side_table.get_constant_args(launch.kwargs["constant_args_idx"]), **launch.kwargs["kwargs"]}
    assert kwargs["HAS_SHARED"] is shared
    if encoded:
        assert kwargs["WRITE_SHARED_SF"] is shared_sf
    if shared_sf:
        assert kwargs["SHARED_BLOCK_M"] == 128
        assert (kwargs["shared_sf_stride_m"], kwargs["shared_sf_stride_k"]) == (1, 128)


@pytest.mark.parametrize("encoded", [False, True])
def test_offline_sm120_ptx_and_cubin(encoded):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX/CUBIN compilation is skipped under TRITON_INTERPRET=1")
    kernel = norm._ergo_residual_norm_mxfp8_kernel if encoded else norm._ergo_residual_norm_kernel
    pointers = {
        "branch_ptr": "*bf16", "shared_ptr": "*bf16", "shared_scale_ptr": "*fp32",
        "post_weight_ptr": "*fp32", "branch_coef_ptr": "*fp32", "residual_coef_ptr": "*fp32",
        "residual_ptr": "*fp32", "next_weight_ptr": "*fp32", "residual_out_ptr": "*fp32", "next_input_ptr": "*bf16",
        "x_fp8_ptr": "*fp8e4nv", "x_sf_ptr": "*i32", "shared_sf_ptr": "*i32",
    }
    constants = dict(hidden_size=4096 if encoded else 1536, eps=1e-12, HAS_SHARED=True, BLOCK=4096 if encoded else 2048)
    if encoded:
        constants.update(WRITE_SHARED_SF=True, SHARED_BLOCK_M=192)
    signature = {key: "i32" if "stride" in key else pointers[key] for key in kernel.arg_names if key not in constants}
    compiled = triton_compile(ASTSource(fn=kernel, signature=signature, constexprs=constants),
                              target=GPUTarget("cuda", 120, 32),
                              options={"num_warps": 16 if encoded else 8, "enable_fp_fusion": False})
    assert ".target sm_120" in compiled.asm["ptx"]
    assert f".entry {kernel.__name__}" in compiled.asm["ptx"]
    assert compiled.asm["cubin"].startswith(b"\x7fELF")
