# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, storage safety and graph replay for the Ergo residual boundary."""

import os

import pytest
import torch

from hyperflare_recipes.components import ergo_residual_norm as norm
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _case(rows, hidden, shared):
    generator = torch.Generator(device="cuda").manual_seed(315)

    def matrix(dtype, padding):
        backing = torch.full((rows, hidden + padding), torch.nan, dtype=dtype, device="cuda")
        values = torch.randint(-16, 17, (rows, hidden), device="cuda", generator=generator)
        backing[:, :hidden] = values.float() / 8
        return backing[:, :hidden]

    branch = matrix(torch.bfloat16, 7)
    residual = matrix(torch.float32, 13)
    gate = torch.linspace(-3, 3, hidden, device="cuda")
    bc, rc = norm.precompute_residual_coefficients(gate)
    weights = dict(post_weight=torch.linspace(0.5, 1.5, hidden, device="cuda"), branch_coef=bc,
                   residual_coef=rc, next_weight=torch.linspace(1.75, 0.25, hidden, device="cuda"), eps=1e-5)
    shared_input = None
    if shared:
        shared_input = matrix(torch.bfloat16, 9)
        weights["shared_scale"] = torch.linspace(0.25, 1.25, hidden, device="cuda")
    return branch, residual, shared_input, weights


def _reference(branch, residual, shared, weights):
    def rms(x, weight):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + weights["eps"]) * weight

    if shared is not None:
        branch = branch + rms(shared, weights["shared_scale"]).bfloat16()
    out = weights["branch_coef"] * rms(branch, weights["post_weight"]) + weights["residual_coef"] * residual
    return out, rms(out, weights["next_weight"]).bfloat16()


def _check_boundary(out, next_input, expected):
    torch.testing.assert_close(out, expected[0], rtol=2e-6, atol=1e-6)
    # FP32 reduction order can move a value across one BF16 rounding boundary.
    torch.testing.assert_close(next_input, expected[1], rtol=0.008, atol=1e-6)


@pytest.mark.parametrize("rows,hidden", [(0, 96), (1, 96), (17, 1536), (3, 4096)])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_padded_residual_boundary(rows, hidden, shared, inplace, prepared):
    branch, residual, shared_input, weights = _case(rows, hidden, shared)
    before = residual.clone()
    expected = _reference(branch, residual, shared_input, weights)
    output = torch.full((rows, hidden + 11), torch.nan, dtype=torch.bfloat16, device="cuda")
    if inplace:
        residual_out = residual
    else:
        destination = torch.full((rows, hidden + 5), torch.nan, device="cuda")
        residual_out = destination[:, :hidden]
    args = dict(shared=shared_input, residual_out=residual_out, next_input=output[:, :hidden])
    if prepared:
        out, next_input = norm.PreparedErgoResidualNorm(**weights)(branch, residual, **args)
    else:
        out, next_input = norm.ergo_residual_norm(branch, residual, **weights, **args)
    assert out is residual_out and next_input is args["next_input"]
    _check_boundary(out, next_input, expected)
    assert torch.isnan(output[:, hidden:]).all()
    if not inplace:
        assert torch.equal(residual, before)
        assert torch.isnan(destination[:, hidden:]).all()


def _quantize(next_input):
    # MegaMoE uses an activation magnitude floor and one power-of-two scale per 32 values.
    groups = next_input.float().reshape(next_input.shape[0], -1, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-4)
    exponent = (amax / 448).log2().ceil().clamp(-126, 127)
    codes = (groups / exponent.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(next_input)
    packed = (exponent + 127).to(torch.uint8).contiguous().view(torch.int32)
    return codes.view(torch.uint8), packed


def _swizzle(packed, block_m):
    rows, cols = packed.shape
    blocks = (rows + block_m - 1) // block_m
    aligned = (block_m + 127) // 128 * 128
    staging = packed.new_full((blocks, aligned, cols), -1)
    logical = torch.arange(rows, device=packed.device)
    staging[logical // block_m, logical % block_m] = packed
    return staging.view(-1, 4, 32, cols).transpose(1, 2).reshape(-1, cols)


@pytest.mark.parametrize("rows", [1, 17, 130])
@pytest.mark.parametrize("block_m", [1, 32, 128, 192])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_exact_mxfp8_workspace_writes(rows, block_m, column_major, sliced):
    hidden = 512
    cols = hidden // 128
    branch, residual, shared, weights = _case(rows, hidden, shared=False)
    weights["next_weight"][:32].zero_()
    expected = _reference(branch, residual, shared, weights)
    padded = (rows + 127) // 128 * 128
    shared_rows = ((rows + block_m - 1) // block_m) * ((block_m + 127) // 128) * 128
    sizes = (rows * (hidden + 16), padded * cols * 4, shared_rows * cols * 4)
    workspace = torch.full((sum(sizes),), 255, dtype=torch.uint8, device="cuda")
    activation, routed, expert = workspace.split(sizes)

    def scale_plane(storage):
        words = storage.view(torch.int32)
        return words.view(cols, -1).t() if column_major else words.view(-1, cols)

    x_fp8 = activation.view(torch.float8_e4m3fn).view(rows, -1)[:, :hidden]
    x_sf, shared_sf = scale_plane(routed), scale_plane(expert)
    out, next_input = norm.PreparedErgoResidualNorm(**weights)(
        branch, residual, residual_out=residual, x_fp8=x_fp8, x_sf=x_sf[:rows],
        shared_sf=shared_sf[:rows] if sliced else shared_sf, shared_block_m=block_m,
    )
    assert out is residual
    _check_boundary(out, next_input, expected)
    # Encoding is exact with respect to the BF16 values delivered to the next sublayer.
    codes, packed = _quantize(next_input)
    assert torch.equal(x_fp8.view(torch.uint8), codes)
    assert torch.equal(x_sf[:rows], packed)
    assert torch.equal(shared_sf, _swizzle(packed, block_m))
    assert (x_sf[rows:] == -1).all()
    assert (activation.view(rows, -1)[:, hidden:] == 255).all()


def test_mxfp8_without_shared_scales():
    branch, residual, shared, weights = _case(17, 4096, shared=True)
    expected = _reference(branch, residual, shared, weights)
    x_fp8 = torch.empty_like(branch, dtype=torch.float8_e4m3fn)
    x_sf = torch.empty((17, 32), device="cuda", dtype=torch.int32)
    out, next_input = norm.ergo_residual_norm(branch, residual, shared=shared, x_fp8=x_fp8, x_sf=x_sf, **weights)
    _check_boundary(out, next_input, expected)
    codes, packed = _quantize(next_input)
    assert torch.equal(x_fp8.view(torch.uint8), codes)
    assert torch.equal(x_sf, packed)


@pytest.mark.parametrize("mode", ["plain", "mxfp8", "mxfp8-sliced"])
def test_fullgraph_and_zero_allocation_replay(mode):
    encoded = mode != "plain"
    sliced_shared = mode == "mxfp8-sliced"
    rows, hidden = 17, 512 if encoded else 96
    branch, residual, shared, weights = _case(rows, hidden, shared=True)
    prepared = norm.PreparedErgoResidualNorm(**weights)
    original = residual.clone()
    expected = _reference(branch, residual, shared, weights)
    next_input = torch.empty_like(branch)
    destinations = dict(residual_out=residual, next_input=next_input)
    outputs = [residual, next_input]
    if encoded:
        x_fp8 = torch.empty_like(branch, dtype=torch.float8_e4m3fn)
        x_sf = torch.empty((rows, hidden // 128), dtype=torch.int32, device="cuda")
        shared_sf = torch.empty((hidden // 128, 128), dtype=torch.int32, device="cuda").t()
        destinations.update(
            x_fp8=x_fp8,
            x_sf=x_sf,
            shared_sf=shared_sf[:rows] if sliced_shared else shared_sf,
            shared_block_m=128,
        )
        outputs.extend((x_fp8.view(torch.uint8), x_sf, shared_sf))

    def step():
        return prepared(branch, residual, shared=shared, **destinations)

    def reset():
        residual.copy_(original)
        next_input.fill_(torch.nan)
        if encoded:
            x_fp8.view(torch.uint8).fill_(255)
            x_sf.fill_(-1)
            shared_sf.fill_(-1)

    def check():
        _check_boundary(residual, next_input, expected)
        if encoded:
            codes, packed = _quantize(next_input)
            assert torch.equal(x_fp8.view(torch.uint8), codes)
            assert torch.equal(x_sf, packed)
            assert torch.equal(shared_sf, _swizzle(packed, 128))

    compiled = torch.compile(step, fullgraph=True, dynamic=False)
    reset()
    compiled()
    check()
    reset()
    assert_cuda_graph_zero_alloc_replay(compiled, outputs, reset=reset, check_determinism=True)
    check()


def test_launch_context_selects_and_restores_device():
    initial = torch.cuda.current_device()
    target = (initial + 1) % torch.cuda.device_count()
    branch = torch.empty(1, device=torch.device("cuda", target))
    context = norm._launch_device_context(branch)
    assert isinstance(context, torch.cuda.device)
    with context:
        assert torch.cuda.current_device() == target
    assert torch.cuda.current_device() == initial


def test_rejects_short_storage_and_shifted_residual_before_writing():
    branch, residual, _, weights = _case(17, 256, shared=False)
    # Row 64, column 1 is one word beyond the allocation after the view offset.
    storage = torch.full((130,), -1, device="cuda", dtype=torch.int32)
    scales = storage.as_strided((17, 2), (1, 65), 1)
    x_fp8 = torch.empty_like(branch, dtype=torch.float8_e4m3fn)
    x_sf = torch.full((17, 2), -1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="shared_sf storage"):
        norm.ergo_residual_norm(branch, residual, **weights, x_fp8=x_fp8, x_sf=x_sf,
                                shared_sf=scales, shared_block_m=128)
    assert (storage == -1).all() and (x_sf == -1).all()
    before = residual.clone()
    shifted = residual.as_strided(residual.shape, residual.stride(), 1)
    with pytest.raises(ValueError, match="residual_out overlaps residual"):
        norm.ergo_residual_norm(branch, residual, **weights, residual_out=shifted)
    assert torch.equal(residual, before)


def test_rejects_undersized_shared_sf_slice_in_eager_and_compiled_modes():
    branch, residual, _, weights = _case(17, 256, shared=False)
    x_fp8 = torch.empty_like(branch, dtype=torch.float8_e4m3fn)
    x_sf = torch.full((17, 2), -1, device="cuda", dtype=torch.int32)
    workspace = torch.full((128, 2), -1, device="cuda", dtype=torch.int32)

    for bad_rows in (1, 16):
        with pytest.raises(ValueError, match="shared_sf"):
            norm.ergo_residual_norm(
                branch, residual, **weights, x_fp8=x_fp8, x_sf=x_sf,
                shared_sf=workspace[:bad_rows], shared_block_m=128,
            )
    assert (workspace == -1).all() and (x_sf == -1).all()

    def compiled_bad(b, r, sf):
        return norm.ergo_residual_norm(b, r, **weights, x_fp8=x_fp8, x_sf=x_sf, shared_sf=sf, shared_block_m=128)

    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="shared_sf"):
        torch.compile(compiled_bad, fullgraph=True, dynamic=False)(branch, residual, workspace[:1])
    assert (workspace == -1).all() and (x_sf == -1).all()
