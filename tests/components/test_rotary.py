# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, PTX int64/zero-spill, and interpreter parity tests for rotary.py."""

import contextlib
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.rotary import (
    CompressedRotary,
    PreparedRotaryAngles,
    _angles,
    _byte_layouts_overlap,
    _exists_linear_mod_in_range,
    _launch_device_context,
    _layouts_overlap_tensors,
    _rotary_guard_storage,
    _rotate,
    _rotate_grouped,
    _tails_self_overlap_2d_grid,
    _two_opposite_terms_hit_interval,
    _validate_cached_rotary,
    _validate_rotary_tensor,
    apply_cached_rotary,
)

# Match tt.addptr instructions whose offset type (after the comma) is 32-bit i32.
_ADDPTR_I32_OFFSET_RE = re.compile(
    r"tt\.addptr\b[^\n]*:\s*(?:tensor<[^>]+>|!tt\.ptr<[^>]+>),\s*(?:tensor<[^>]*x)?i32\b"
)
_ADDPTR_RE = re.compile(r"tt\.addptr\b")


def _make_fake_wrap(launched):
    class _Subscriptable:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self.fn, grid, args, kwargs))

            return _launch

    def _wrap(fn):
        return _Subscriptable(fn)

    return _wrap


def _sample_config():
    return SimpleNamespace(
        text={
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "factor": 16.0,
            },
        }
    )


def _reference_angles(positions, frequencies, *, split):
    pos = positions.reshape(-1).clamp_min(0).to(torch.float32)[:, None]
    ang = pos * frequencies.to(torch.float32)[None, :]
    cos, sin = torch.cos(ang), torch.sin(ang)
    if split:
        return torch.cat((cos, sin), dim=-1)
    return torch.stack((cos, sin), dim=-1)


def _reference_rotate(tensor, cos, sin, *, inverse=False):
    out = tensor.clone()
    tail = out[..., -64:].to(torch.float32)
    a = tail[..., 0::2]
    b = tail[..., 1::2]
    s = -sin if inverse else sin
    if tensor.ndim == 3:
        c = cos[:, None, :]
        s = s[:, None, :]
    else:
        c = cos
    ra = (a * c - b * s).to(tensor.dtype)
    rb = (a * s + b * c).to(tensor.dtype)
    rotated_tail = torch.stack((ra, rb), dim=-1).flatten(-2)
    out[..., -64:] = rotated_tail
    return out


def _find_ptxas_blackwell():
    candidates = [
        shutil.which("ptxas-blackwell"),
        shutil.which("ptxas"),
        "/usr/local/cuda/bin/ptxas",
    ]
    triton_ptxas = os.path.join(
        os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell"
    )
    candidates.insert(0, triton_ptxas)
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _compile_sm120_and_check_spills(kernel, signature, constexprs, tmp_path, tag):
    target = GPUTarget("cuda", 120, 32)
    src = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    compiled = triton.compile(src, target=target)
    ttir = compiled.asm["ttir"]
    addptrs = _ADDPTR_RE.findall(ttir)
    assert addptrs, f"expected tt.addptr instructions in {tag}"
    bad = _ADDPTR_I32_OFFSET_RE.findall(ttir)
    assert not bad, f"found 32-bit tt.addptr offsets in {tag}: {bad[:3]}"

    ptxas = _find_ptxas_blackwell()
    assert ptxas is not None, "ptxas-blackwell is required for SM120 spill verification"
    ptx_path = tmp_path / f"{tag}.ptx"
    cubin_path = tmp_path / f"{tag}.cubin"
    ptx_path.write_text(compiled.asm["ptx"])
    proc = subprocess.run(
        [
            ptxas,
            "-arch=sm_120a",
            "--warn-on-spills",
            "--warning-as-error",
            str(ptx_path),
            "-o",
            str(cubin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ptxas spill/error for {tag}:\n{proc.stderr}"


def test_tails_self_overlap_matches_bruteforce_oracle():
    def brute(rows, heads, s0, s1, slice_w):
        intervals = []
        for r in range(rows):
            for h in range(heads):
                base = r * s0 + h * s1
                intervals.append((base, base + slice_w))
        intervals.sort()
        for i in range(1, len(intervals)):
            if intervals[i][0] < intervals[i - 1][1]:
                return True
        return False

    for rows in (1, 2, 3, 5, 8):
        for heads in (1, 2, 3, 5, 8):
            for slice_w in (4, 8):
                for s0 in (2, 4, 6, 8, 12, 16, 20, 40):
                    for s1 in (2, 4, 6, 8, 10, 12, 16, 24):
                        expected = brute(rows, heads, s0, s1, slice_w)
                        got = _tails_self_overlap_2d_grid(rows, heads, s0, s1, slice_w)
                        assert got == expected, (
                            f"mismatch for rows={rows}, heads={heads}, "
                            f"s0={s0}, s1={s1}, slice_w={slice_w}: got {got}, expected {expected}"
                        )

    # Large non-nested grid check must remain O(slice_width) and exact.
    assert _tails_self_overlap_2d_grid(100_000, 100_000, 128, 192, 64) is True
    assert _tails_self_overlap_2d_grid(3, 3, 192, 128, 64) is False
    assert _tails_self_overlap_2d_grid(3, 4, 192, 128, 64) is True


def test_exact_strided_overlap_handles_interleaved_unequal_and_nonnested_views():
    # 1. Interleaved (N, H, 3, D).transpose(1, 2).unbind(1) Q/K are strictly disjoint.
    qkv = torch.empty((2, 2, 3, 64), dtype=torch.float16)
    q, k, _ = qkv.transpose(1, 2).unbind(1)
    assert not _layouts_overlap_tensors(q, k, allow_data_ptr=True)

    # 2. Unequal periodic strides with disjoint element sets are strictly disjoint.
    arena = torch.empty((5, 1, 64), dtype=torch.float16)
    q_u = arena[:4:2]  # rows 0, 2
    k_u = arena[1::3]  # rows 1, 4
    assert not _layouts_overlap_tensors(q_u, k_u, allow_data_ptr=True)
    # Unequal periodic strides that collide at row 2 are caught.
    k_hit = arena[2::3]
    assert _layouts_overlap_tensors(q_u, k_hit, allow_data_ptr=True)

    # 3. Non-nested 3D layout (3, 2, 64) with strides (512, 768, 1) vs disjoint scratch slice [64:256).
    buf = torch.empty(1856, dtype=torch.float32)
    x = buf.as_strided((3, 2, 64), (512, 768, 1))
    angles_disjoint = buf[64:256].view(3, 32, 2)
    assert not _layouts_overlap_tensors(
        x, angles_disjoint, a_tail_offset=0, a_tail_width=64, allow_data_ptr=True
    )
    # Slice hitting element 512 (row 1, head 0) is caught.
    angles_hit = buf[512:704].view(3, 32, 2)
    assert _layouts_overlap_tensors(
        x, angles_hit, a_tail_offset=0, a_tail_width=64, allow_data_ptr=True
    )

    # 4. Zero-stride broadcast read-only Q vs disjoint Q_out must not divide by zero.
    xb = torch.empty((27, 64), device="meta", dtype=torch.float16)
    qb = xb[::13].expand(2, -1, -1)
    q_out_b = xb[1:12:2].view(2, 3, 64)
    assert not _layouts_overlap_tensors(q_out_b, qb, allow_data_ptr=False)

    # 5. Large 2-axis unequal-stride disjoint layouts solved exactly via O(log) Euclidean solver.
    assert not _byte_layouts_overlap(
        0, ((8200, 262144),), 128,
        128, ((8200, 262160),), 128,
    )
    # 6. Large 8200-row strided Q/K views with residue interval > 4096 remain provably disjoint.
    n = 8200
    buf_big = torch.empty(n * 104000, dtype=torch.float16, device="meta")
    q_big = buf_big.as_strided((n, 128, 256), (104000, 256, 1))
    k_big = buf_big.as_strided((n, 16, 256), (104008, 256, 1), 32768)
    cache_big = torch.empty((1, 256), dtype=torch.float32, device="meta")
    pos_big = torch.zeros(n, dtype=torch.int32, device="meta")
    _validate_cached_rotary(q_big, k_big, cache_big, pos_big, q_big, k_big, False, allow_data_ptr=False)

    # 7. Logarithmic worst-case check (a = m - 1 with m = 1e9) and 3-term large disjoint layout.
    big_m = 1_000_000_000
    assert not _exists_linear_mod_in_range(big_m - 2, big_m - 1, 1, 1, big_m)
    assert not _two_opposite_terms_hit_interval(0, big_m - 2, big_m - 1, 0, big_m - 1, big_m, 1 - big_m, 1 - big_m)
    big_n = 10_000
    head_bytes = 128
    assert not _byte_layouts_overlap(
        big_n * head_bytes,
        ((big_n, big_n * head_bytes), (2, (big_n + 1) * head_bytes)),
        head_bytes,
        0,
        ((big_n, (big_n + 1) * head_bytes),),
        head_bytes,
    )
    # Shared outer stride merges across layouts, collapsing 3-term disjoint layout into O(log) 2-term check.
    padded_row = 256 * big_n + 2
    assert not _byte_layouts_overlap(
        0, ((big_n, padded_row),), 128,
        128, ((big_n, 256), (big_n, padded_row)), 128,
    )
    # Two distinct large-count inner strides with a shared outer stride: sorting by
    # largest stride first reduces to the exact 2-term solver without hitting DFS caps.
    wide_n = 8194
    wide_row = (4 * wide_n + 1) * 128
    assert not _byte_layouts_overlap(
        0, ((wide_n, wide_row), (wide_n, 256)), 128,
        128, ((wide_n, wide_row), (wide_n, 512)), 128,
    )
    assert _byte_layouts_overlap(
        0, ((wide_n, wide_row), (wide_n, 256)), 128,
        256, ((wide_n, wide_row), (wide_n, 512)), 128,
    )
    # Three distinct strides where the smallest-span term has span 1 and the other two are
    # large and coprime-free (gcd=512): dynamic MRV branches on the span-1 axis first.
    assert not _byte_layouts_overlap(
        0, ((16384, 1024), (2, 384)), 128,
        128, ((16384, 1536),), 128,
    )
    assert _byte_layouts_overlap(
        0, ((16384, 1024), (2, 384)), 128,
        0, ((16384, 1536),), 128,
    )

    # 8. Exactness oracle for _two_opposite_terms_hit_interval across randomized parameters.
    import random

    rng = random.Random(2026)
    for _ in range(1000):
        l0 = rng.randint(-5, 5)
        u0 = l0 + rng.randint(0, 12)
        l1 = rng.randint(-5, 5)
        u1 = l1 + rng.randint(0, 12)
        s0 = rng.randint(1, 35)
        s1 = rng.randint(1, 35)
        lo = rng.randint(-100, 100)
        hi = lo + rng.randint(0, 25)
        expected = any(
            lo <= c0 * s0 - c1 * s1 <= hi
            for c0 in range(l0, u0 + 1)
            for c1 in range(l1, u1 + 1)
        )
        got = _two_opposite_terms_hit_interval(l0, u0, s0, l1, u1, s1, lo, hi)
        assert got == expected, f"mismatch for {(l0, u0, s0, l1, u1, s1, lo, hi)}: {got} != {expected}"


def test_prepared_rotary_angles_init_and_lifecycle_contracts(monkeypatch):
    freqs = torch.linspace(0.01, 1.0, 32, dtype=torch.float32)
    pos = torch.arange(4, dtype=torch.int64)

    with pytest.raises(TypeError, match="split must be a bool"):
        PreparedRotaryAngles(pos, freqs, split=1)
    with pytest.raises(TypeError, match="torch.Tensor"):
        PreparedRotaryAngles([0, 1], freqs)
    with pytest.raises(ValueError, match="at least one dimension"):
        PreparedRotaryAngles(torch.tensor(3, dtype=torch.int64), freqs)
    with pytest.raises(ValueError, match="int32 or int64"):
        PreparedRotaryAngles(torch.arange(4, dtype=torch.float32), freqs)
    with pytest.raises(ValueError, match="int32 or int64"):
        PreparedRotaryAngles(torch.ones(4, dtype=torch.bool), freqs)
    with pytest.raises(ValueError, match="contiguous"):
        PreparedRotaryAngles(torch.arange(8, dtype=torch.int64)[::2], freqs)
    with pytest.raises(ValueError, match="lazy-negated"):
        PreparedRotaryAngles(torch._neg_view(pos), freqs)
    with pytest.raises(ValueError, match="shape"):
        PreparedRotaryAngles(pos, freqs[:16])
    with pytest.raises(ValueError, match="float32"):
        PreparedRotaryAngles(pos, freqs.to(torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        PreparedRotaryAngles(pos, torch.linspace(0.01, 1.0, 64)[::2])

    # Oversized gridDim.x rejected cleanly on meta tensor.
    big_pos = torch.empty(((1 << 31),), dtype=torch.int32, device="meta")
    meta_freqs = torch.empty((32,), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="gridDim.x"):
        PreparedRotaryAngles(big_pos, meta_freqs)

    # Bad buffers.zeros return values rejected cleanly.
    bad_shape_buf = SimpleNamespace(zeros=lambda shape, dtype: torch.zeros((2, 64), dtype=dtype))
    with pytest.raises(ValueError, match="shape"):
        PreparedRotaryAngles(pos, freqs, buffers=bad_shape_buf, split=True)

    bad_dtype_buf = SimpleNamespace(zeros=lambda shape, dtype: torch.zeros(shape, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="float32"):
        PreparedRotaryAngles(pos, freqs, buffers=bad_dtype_buf, split=True)

    # Allocator returning FakeTensor for real positions/frequencies rejected at construction time.
    def _fake_alloc(shape, dtype):
        with FakeTensorMode():
            return torch.zeros(shape, dtype=dtype)

    with pytest.raises(ValueError, match="cannot mix real and FakeTensor"):
        PreparedRotaryAngles(pos, freqs, buffers=SimpleNamespace(zeros=_fake_alloc), split=True)

    # Buffer aliasing positions via shared backing storage rejected.
    raw = torch.zeros(1024, dtype=torch.uint8)
    pos_in_raw = raw[:16].view(torch.int32)
    alias_buf = SimpleNamespace(zeros=lambda shape, dtype: raw[: 4 * 64 * 4].view(torch.float32).view(shape))
    with pytest.raises(ValueError, match="alias positions"):
        PreparedRotaryAngles(pos_in_raw, freqs, buffers=alias_buf, split=True)

    # Disjoint slices of the SAME backing storage are accepted.
    raw2 = torch.zeros(2048, dtype=torch.uint8)
    pos_disjoint = raw2[:16].view(torch.int32)
    disjoint_buf2 = SimpleNamespace(
        zeros=lambda shape, dtype: raw2[64 : 64 + 4 * 64 * 4].view(torch.float32).view(shape)
    )
    ok_angles = PreparedRotaryAngles(pos_disjoint, freqs, buffers=disjoint_buf2, split=True)
    assert ok_angles.values.shape == (4, 64)

    # Lifecycle checks with subscriptable wrap_triton mock.
    launched = []
    monkeypatch.setattr(torch.library, "wrap_triton", _make_fake_wrap(launched))

    bound = PreparedRotaryAngles(pos, freqs, split=True)
    # Calling bound apply() before computing angles is rejected.
    with pytest.raises(RuntimeError, match="must be invoked before apply"):
        bound.apply(torch.zeros((4, 64), dtype=torch.bfloat16))
    # A failed launch must not mark bound values as computed.
    def _boom_wrap(_fn):
        class _Boom:
            def __getitem__(self, _grid):
                def _raise(*_a, **_kw):
                    raise RuntimeError("simulated launch failure")
                return _raise
        return _Boom()

    monkeypatch.setattr(torch.library, "wrap_triton", _boom_wrap)
    with pytest.raises(RuntimeError, match="simulated launch failure"):
        bound()
    assert not bound._computed
    with pytest.raises(RuntimeError, match="must be invoked before apply"):
        bound.apply(torch.zeros((4, 64), dtype=torch.bfloat16))

    monkeypatch.setattr(torch.library, "wrap_triton", _make_fake_wrap(launched))
    # Passing mismatched positions length to bound instance must fail (prevents OOB write).
    with pytest.raises(ValueError, match="shape"):
        bound(torch.arange(6, dtype=torch.int64))
    # Computing angles enables bound apply().
    bound()
    bound.apply(torch.zeros((4, 64), dtype=torch.bfloat16))
    assert launched[-1][0] is _rotate

    # Zero-row bound instance skips kernel launch cleanly.
    prev = len(launched)
    zero_angles = PreparedRotaryAngles(torch.empty((0,), dtype=torch.int64), freqs, split=True)
    assert zero_angles().shape == (0, 64)
    assert len(launched) == prev

    # 2D contiguous positions supported (e.g., (batch, width)).
    pos_2d = torch.arange(6, dtype=torch.int32).view(2, 3)
    angles_2d = PreparedRotaryAngles(pos_2d, freqs, split=False)
    assert angles_2d.values.shape == (6, 32, 2)
    angles_2d()
    assert launched[-1][1] == (6,)

    # Functional mode: idempotent, rejects missing positions/values, and sizes output to dynamic positions.
    func = bound.functional()
    assert func.functional() is func
    with pytest.raises(ValueError, match="requires explicit positions"):
        func()
    with pytest.raises(ValueError, match="requires explicit values"):
        func.apply(torch.zeros((4, 64), dtype=torch.bfloat16))
    dyn_out = func(torch.arange(7, dtype=torch.int64))
    assert dyn_out.shape == (7, 64)
    assert launched[-1][1] == (7,)


def test_apply_and_compressed_rotary_contracts(monkeypatch):
    launched = []
    monkeypatch.setattr(torch.library, "wrap_triton", _make_fake_wrap(launched))

    freqs = torch.linspace(0.01, 1.0, 32, dtype=torch.float32)
    pos = torch.arange(4, dtype=torch.int64)
    angles = PreparedRotaryAngles(pos, freqs, split=True)
    values = angles()
    x = torch.zeros((4, 8, 128), dtype=torch.bfloat16)

    # Split/non-split mismatch and bad values contracts.
    with pytest.raises(TypeError, match="inverse must be a bool"):
        angles.apply(x, values, inverse=1)
    with pytest.raises(ValueError, match="shape"):
        angles.apply(x, values.view(4, 32, 2))
    with pytest.raises(ValueError, match="float32"):
        angles.apply(x, values.to(torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        angles.apply(x, torch.zeros((8, 64), dtype=torch.float32)[::2])

    # Tensor shape/dtype/stride/self-overlap contracts (including nonrotary prefix overlap!).
    with pytest.raises(ValueError, match="2D or 3D"):
        angles.apply(torch.zeros((4, 2, 2, 64), dtype=torch.bfloat16), values)
    with pytest.raises(ValueError, match="at least 64"):
        angles.apply(torch.zeros((4, 32), dtype=torch.bfloat16), values)
    with pytest.raises(ValueError, match="dtype"):
        angles.apply(torch.zeros((4, 64), dtype=torch.int32), values)
    with pytest.raises(ValueError, match="unit last-dimension stride"):
        angles.apply(torch.zeros((4, 128), dtype=torch.bfloat16)[:, ::2], values)
    with pytest.raises(ValueError, match="strictly positive"):
        angles.apply(torch.zeros((1, 8, 64), dtype=torch.bfloat16).expand(4, 8, 64), values)
    with pytest.raises(ValueError, match="strictly positive"):
        angles.apply(torch.zeros((4, 1, 64), dtype=torch.bfloat16).expand(4, 8, 64), values)
    with pytest.raises(ValueError, match="overlap in memory"):
        raw = torch.zeros(1024, dtype=torch.bfloat16)
        overlapping_2d = torch.as_strided(raw, (4, 64), (32, 1))
        angles.apply(overlapping_2d, values)
    with pytest.raises(ValueError, match="overlap in memory"):
        # Row 0's rotated tail [64, 128) IS row 1's nonrotary prefix [64, 128) -> must reject!
        raw_prefix = torch.ones(192, dtype=torch.bfloat16)
        prefix_overlap = torch.as_strided(raw_prefix, (2, 128), (64, 1))
        angles.apply(prefix_overlap, values[:2])
    with pytest.raises(ValueError, match="overlap in memory"):
        raw = torch.zeros(4096, dtype=torch.bfloat16)
        overlapping_3d = torch.as_strided(raw, (3, 3, 64), (128, 64, 1))
        angles.apply(overlapping_3d, values[:3])
    with pytest.raises(ValueError, match="lazy-negated"):
        angles.apply(torch._neg_view(x), values)

    # Independent torch.frombuffer overlap & misalignment rejected.
    buf = bytearray(8192)
    t_view = torch.frombuffer(buf, dtype=torch.bfloat16, count=4 * 128, offset=0).view(4, 128)
    v_overlap = torch.frombuffer(buf, dtype=torch.float32, count=4 * 64, offset=128).view(4, 64)
    with pytest.raises(ValueError, match="alias shared angles"):
        angles.apply(t_view, v_overlap)

    v_misaligned = torch.frombuffer(buf, dtype=torch.float32, count=4 * 64, offset=2).view(4, 64)
    with pytest.raises(ValueError, match="naturally aligned"):
        angles.apply(t_view, v_misaligned)

    # Disjoint frombuffer regions accepted!
    v_disjoint = torch.frombuffer(buf, dtype=torch.float32, count=4 * 64, offset=4096).view(4, 64)
    angles.apply(t_view, v_disjoint)
    assert launched[-1][0] is _rotate

    # gridDim.y limit enforced on meta tensor.
    meta_freqs = torch.empty((32,), dtype=torch.float32, device="meta")
    meta_pos = torch.empty((1,), dtype=torch.int32, device="meta")
    meta_angles = PreparedRotaryAngles(meta_pos, meta_freqs, split=True)
    meta_angles()
    huge_heads = torch.empty((1, 8 * 65536, 64), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="gridDim.y"):
        meta_angles.apply(huge_heads)

    # Zero-row / zero-head apply skips launch cleanly.
    prev_len = len(launched)
    angles.apply(torch.empty((0, 8, 64), dtype=torch.bfloat16), torch.empty((0, 64), dtype=torch.float32))
    angles.apply(torch.empty((4, 0, 64), dtype=torch.bfloat16), values)
    assert len(launched) == prev_len

    # CompressedRotary config & apply contracts.
    bad_cfg = _sample_config()
    bad_cfg.text["rope_scaling"]["factor"] = 0.0
    with pytest.raises(ValueError, match="factor"):
        CompressedRotary(bad_cfg, "cpu")
    bad_cfg2 = _sample_config()
    bad_cfg2.text["rope_theta"] = 1.0
    with pytest.raises(ValueError, match="rope_theta"):
        CompressedRotary(bad_cfg2, "cpu")

    rotary = CompressedRotary(_sample_config(), "cpu")
    with pytest.raises(TypeError, match="compressed must be a bool"):
        rotary.apply(x, pos, compressed=1)
    with pytest.raises(ValueError, match="positions count must match"):
        rotary.apply(x, torch.arange(3, dtype=torch.int64), compressed=True)
    with pytest.raises(ValueError, match="contiguous"):
        rotary.apply(x, torch.arange(8, dtype=torch.int64)[::2], compressed=True)
    rotary.apply(x, pos, compressed=True, inverse=False)
    assert launched[-1][0] is _rotate
    assert launched[-1][1] == (4, 8)


def test_apply_cached_rotary_fake_and_eager_contracts():
    q_cpu = torch.zeros((4, 8, 64), dtype=torch.bfloat16)
    k_cpu = torch.zeros((4, 8, 64), dtype=torch.bfloat16)
    cache_cpu = torch.zeros((16, 64), dtype=torch.float32)
    pos_cpu = torch.arange(4, dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA tensors"):
        apply_cached_rotary(q_cpu, k_cpu, cache_cpu, pos_cpu, q_cpu, k_cpu, True)

    for dev in ("cuda:0", "meta"):
        with FakeTensorMode():
            # Vision qkv.unbind(1) in-place layout passes.
            qkv = torch.empty((16, 3, 12, 64), dtype=torch.bfloat16, device=dev)
            q, k, _ = qkv.unbind(1)
            cache = torch.empty((32, 64), dtype=torch.float32, device=dev)
            pos = torch.empty((16,), dtype=torch.int32, device=dev)
            apply_cached_rotary(q, k, cache, pos, q, k, True)

            # Interleaved (N, H, 3, D).transpose(1, 2).unbind(1) layout also passes!
            qkv_int = torch.empty((2, 2, 3, 64), dtype=torch.float16, device=dev)
            qi, ki, _ = qkv_int.transpose(1, 2).unbind(1)
            apply_cached_rotary(qi, ki, cache, pos.narrow(0, 0, 2), qi, ki, False)

            # Out-of-place disjoint outputs pass.
            q_out = torch.empty_like(q)
            k_out = torch.empty_like(k)
            apply_cached_rotary(q, k, cache, pos, q_out, k_out, False)

            # Cross-alias q_out == k rejected.
            with pytest.raises(ValueError, match="q_out must not alias k"):
                apply_cached_rotary(q, k, cache, pos, k, k_out, True)

            # Partial overlap between q_out and q rejected (use narrow for CPU-only PyTorch FakeTensor).
            flat = torch.empty((16, 13, 64), dtype=torch.bfloat16, device=dev)
            with pytest.raises(ValueError, match="partially alias"):
                apply_cached_rotary(
                    flat.narrow(1, 0, 12), k, cache, pos, flat.narrow(1, 1, 12), k_out, True
                )

            # Overlapping shifted view of qkv where k_out overlaps both k and q rejected.
            qkv_flat = qkv.view(16, 36, 64)
            with pytest.raises(ValueError, match="alias"):
                apply_cached_rotary(
                    qkv_flat.narrow(1, 0, 12),
                    qkv_flat.narrow(1, 12, 12),
                    cache,
                    pos,
                    qkv_flat.narrow(1, 0, 12),
                    qkv_flat.narrow(1, 6, 12),
                    True,
                )

            # Invalid dtypes, odd rotary_dim, oversized rotary_dim, broadcast outputs rejected.
            with pytest.raises(ValueError, match="float16 or bfloat16"):
                apply_cached_rotary(
                    q.to(torch.float32), k.to(torch.float32), cache, pos,
                    q_out.to(torch.float32), k_out.to(torch.float32), True,
                )
            with pytest.raises(ValueError, match="even"):
                apply_cached_rotary(q, k, torch.empty((32, 63), dtype=torch.float32, device=dev), pos, q, k, True)
            with pytest.raises(ValueError, match="rotary_dim"):
                apply_cached_rotary(q, k, torch.empty((32, 128), dtype=torch.float32, device=dev), pos, q, k, True)
            with pytest.raises(ValueError, match="strictly positive"):
                bad_q_out = torch.empty((1, 12, 64), dtype=torch.bfloat16, device=dev).expand(16, 12, 64)
                apply_cached_rotary(q, k, cache, pos, bad_q_out, k_out, True)
            # Misaligned 16-byte vector row stride, head stride, base offset, and rotary_dim rejected.
            q_out_pad = torch.empty((2, 1, 65), dtype=torch.bfloat16, device=dev)[..., :64]
            with pytest.raises(ValueError, match="16-byte aligned"):
                apply_cached_rotary(q[:2, :1], k[:2, :1], cache, pos[:2], q_out_pad, k[:2, :1], False)
            q_head_pad = torch.empty((2, 2, 65), dtype=torch.bfloat16, device=dev)[..., :64]
            with pytest.raises(ValueError, match="16-byte aligned"):
                apply_cached_rotary(q_head_pad, k[:2, :1], cache, pos[:2], q[:2, :2], k[:2, :1], False)
            q_base_off = torch.empty((2, 1, 72), dtype=torch.bfloat16, device=dev)[..., 1:65]
            with pytest.raises(ValueError, match="16-byte aligned"):
                apply_cached_rotary(q_base_off, k[:2, :1], cache, pos[:2], q[:2, :1], k[:2, :1], False)
            cache_unaligned_rot = torch.empty((32, 12), dtype=torch.float32, device=dev)
            with pytest.raises(ValueError, match="multiple of 16"):
                apply_cached_rotary(q, k, cache_unaligned_rot, pos, q, k, False)

    # Unbacked SymInt tracing through _validate_rotary_tensor and _fake_cached_rotary never raises GuardOnDataDependentSymNode.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        u_nnz = shape_env.create_unbacked_symint()
        torch._check(u_nnz >= 1)
        x_u = torch.empty((u_nnz, 64), dtype=torch.bfloat16, device="cuda:1")
        _validate_rotary_tensor(
            x_u,
            dtypes=(torch.float16, torch.bfloat16, torch.float32),
            min_width=64,
            tail_width=64,
            allow_data_ptr=False,
        )
        q_u = torch.empty((u_nnz, 4, 64), dtype=torch.bfloat16, device="cuda:0")
        k_u = torch.empty((u_nnz, 4, 64), dtype=torch.bfloat16, device="cuda:0")
        cache_u = torch.empty((128, 64), dtype=torch.float32, device="cuda:0")
        pos_u = torch.empty((u_nnz,), dtype=torch.int32, device="cuda:0")
        apply_cached_rotary(q_u, k_u, cache_u, pos_u, q_u, k_u, True)


def test_escaped_fake_tensor_skips_cuda_device_context_and_allocates_safely(monkeypatch):
    device_enters = []

    @contextlib.contextmanager
    def _spy_device(dev):
        device_enters.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _spy_device)
    launched = []
    monkeypatch.setattr(torch.library, "wrap_triton", _make_fake_wrap(launched))

    mode1 = FakeTensorMode()
    mode2 = FakeTensorMode()
    with mode1:
        pos1 = torch.empty((8,), dtype=torch.int64, device="cuda:1")
        freq1 = torch.empty((32,), dtype=torch.float32, device="cuda:1")
        x1 = torch.empty((8, 4, 128), dtype=torch.bfloat16, device="cuda:1")
    with mode2:
        freq2 = torch.empty((32,), dtype=torch.float32, device="cuda:1")

    angles = PreparedRotaryAngles(pos1, freq1, split=True)
    assert angles.values.shape == (8, 64)
    angles()
    angles.apply(x1)
    func = angles.functional()
    vals = func(pos1)
    assert vals.shape == (8, 64)
    func.apply(x1, vals)

    with mode1:
        with FunctionalTensorMode():
            ft = FunctionalTensor.to_functional(x1)
        cpp_ft = torch._to_functional_tensor(x1)
    with _launch_device_context(ft):
        pass
    with _launch_device_context(cpp_ft):
        pass
    assert device_enters == []

    with pytest.raises(ValueError, match="distinct FakeTensorMode"):
        PreparedRotaryAngles(pos1, freq2)

    # Dynamo _launch_device_context respects CUDA availability and device_count bounds.
    from hyperflare_recipes.components import rotary as rotary_mod

    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
        mp.setattr(rotary_mod, "_cuda_is_available", lambda: False)
        with _launch_device_context(x1):
            pass
        assert device_enters == []

        mp.setattr(rotary_mod, "_cuda_is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        with _launch_device_context(x1):
            pass
        assert device_enters == []

        mp.setattr(torch.cuda, "device_count", lambda: 2)
        with _launch_device_context(x1):
            pass
        assert device_enters == [torch.device("cuda:1")]

    # Dynamo fullgraph tracing with data-dependent unbacked SymInt (x[mask]) succeeds
    # without data-dependent guard errors and emits flare::rotary_guard_storage + wrap_triton.
    if os.environ.get("TRITON_INTERPRET") != "1":
        from torch.utils import _triton as _triton_utils

        monkeypatch.undo()
        captured_graphs = []

        def _capture_backend(gm, example_inputs):
            captured_graphs.append(gm)
            return lambda *args: (args[2],)

        with monkeypatch.context() as mp:
            if not _triton_utils.has_triton():
                mp.setattr(_triton_utils, "has_triton", lambda: True)
            with FakeTensorMode():
                freqs_cuda = torch.empty((32,), dtype=torch.float32, device="cuda:0")
                pos_cuda = torch.empty((4,), dtype=torch.int64, device="cuda:0")
                func_cuda = PreparedRotaryAngles(pos_cuda, freqs_cuda, split=True).functional()

                def fn_unbacked_dynamo(x, mask):
                    selected = x[mask]
                    v = torch.zeros((selected.shape[0], 64), device=x.device, dtype=torch.float32)
                    func_cuda.apply(selected, v)
                    return selected

                x_dyn = torch.empty((8, 64), dtype=torch.bfloat16, device="cuda:0")
                mask_dyn = torch.empty((8,), dtype=torch.bool, device="cuda:0")
                torch.compile(
                    fn_unbacked_dynamo, backend=_capture_backend, fullgraph=True, dynamic=True
                )(x_dyn, mask_dyn)
        assert len(captured_graphs) == 1
        node_targets = [str(n.target) for n in captured_graphs[0].graph.nodes]
        assert any("rotary_guard_storage" in t for t in node_targets)
        assert any("triton_kernel_wrapper" in t for t in node_targets)
        torch._dynamo.reset()


def test_make_fx_emits_storage_guards_and_rejects_runtime_aliases_and_shape_drift(monkeypatch):
    launched = []
    monkeypatch.setattr(torch.library, "wrap_triton", _make_fake_wrap(launched))

    freqs = torch.linspace(0.01, 1.0, 32, dtype=torch.float32)
    pos = torch.arange(4, dtype=torch.int64)
    angles_op = PreparedRotaryAngles(pos, freqs, split=True).functional()

    def fn_apply(x, v):
        angles_op.apply(x, v)
        return x

    x0 = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
    v0 = torch.zeros((4, 64), dtype=torch.float32)
    gm = make_fx(fn_apply, tracing_mode="fake")(x0, v0)
    guard_nodes = [n for n in gm.graph.nodes if "rotary_guard_storage" in str(n.target)]
    assert len(guard_nodes) == 1

    gm(x0, v0)

    # Runtime aliasing via independent frombuffer rejected by traced guard.
    buf = bytearray(8192)
    x_buf = torch.frombuffer(buf, dtype=torch.bfloat16, count=4 * 128, offset=0).view(4, 1, 128)
    v_alias = torch.frombuffer(buf, dtype=torch.float32, count=4 * 64, offset=128).view(4, 64)
    gm_1h = make_fx(fn_apply, tracing_mode="fake")(
        torch.zeros((4, 1, 128), dtype=torch.bfloat16), v0
    )
    with pytest.raises(ValueError, match="must not alias"):
        gm_1h(x_buf, v_alias)

    # Runtime broadcast stride rejected by traced guard.
    x_bcast = torch.zeros((1, 8, 128), dtype=torch.bfloat16).expand(4, 8, 128)
    with pytest.raises(ValueError, match="strictly positive"):
        gm(x_bcast, v0)

    # Traced static launch geometry/strides are bound in flare::rotary_guard_storage:
    # replaying a traced strided slice (row_stride=2048) with a contiguous tensor (row_stride=1024)
    # must fail closed instead of launching with stale captured strides.
    x_strided_trace = torch.zeros((4, 16, 128), dtype=torch.bfloat16)[:, :8, :]
    gm_strided = make_fx(fn_apply, tracing_mode="fake")(x_strided_trace, v0)
    gm_strided(x_strided_trace, v0)
    with pytest.raises(ValueError, match="row stride changed after tracing"):
        gm_strided(torch.zeros((4, 8, 128), dtype=torch.bfloat16), v0)
    with pytest.raises(ValueError, match="row count changed after tracing"):
        gm_strided(
            torch.zeros((2, 16, 128), dtype=torch.bfloat16)[:, :8, :],
            torch.zeros((2, 64), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="head count changed after tracing"):
        gm_strided(torch.zeros((4, 16, 128), dtype=torch.bfloat16)[:, :4, :], v0)

    # Symbolic tracing of bound PreparedRotaryAngles catches mismatched runtime positions length!
    def fn_bound_sym(p_init, p_run, f):
        bound_sym = PreparedRotaryAngles(p_init, f, split=True)
        return bound_sym(p_run)

    p2 = torch.zeros(2, dtype=torch.int64)
    gm_sym = make_fx(fn_bound_sym, tracing_mode="symbolic")(p2, p2.clone(), freqs)
    assert any("rotary_guard_storage" in str(n.target) for n in gm_sym.graph.nodes)
    gm_sym(p2, p2.clone(), freqs)
    with pytest.raises(ValueError, match="shape"):
        gm_sym(p2, torch.zeros(3, dtype=torch.int64), freqs)

    # CompressedRotary.apply emits flare::rotary_guard_storage and checks positions/tensor row parity at runtime.
    def fn_comp(x, p, f):
        rotary_local = CompressedRotary.__new__(CompressedRotary)
        rotary_local.frequencies = {True: f}
        rotary_local.apply(x, p, compressed=True)
        return x

    gm_c = make_fx(fn_comp, tracing_mode="fake")(x0, pos, freqs)
    assert any("rotary_guard_storage" in str(n.target) for n in gm_c.graph.nodes)
    gm_c(x0, pos, freqs)
    with pytest.raises(ValueError, match="positions count must match"):
        gm_c(x0, torch.arange(3, dtype=torch.int64), freqs)

    # Guard validates exact traced heads_per_cta specialization against CUDA gridDim.y limit.
    big_h = torch.empty((1, 65536, 64), dtype=torch.bfloat16)
    one_ang = torch.empty((1, 32, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="gridDim.y"):
        _rotary_guard_storage(big_h, [one_ang], 0, 64, False, 1)
    # Under grouped heads_per_cta=8 specialization, 65536 heads fits in grid_y=8192 <= 65535.
    _rotary_guard_storage(big_h, [one_ang], 0, 64, False, 8)


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="PTX compilation disabled under TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("pos_ty", ["*i32", "*i64"])
def test_sm120_ptx_angles_int64_and_zero_spills(split, pos_ty, tmp_path):
    _compile_sm120_and_check_spills(
        _angles,
        signature={"Positions": pos_ty, "Frequencies": "*fp32", "Angles": "*fp32"},
        constexprs={"SPLIT": split},
        tmp_path=tmp_path,
        tag=f"angles_split{int(split)}_{pos_ty.strip('*')}",
    )


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="PTX compilation disabled under TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("stride_ty", ["i32", "i64"])
@pytest.mark.parametrize(
    "shared,split",
    [(False, False), (True, False), (True, True)],
)
def test_sm120_ptx_rotate_int64_and_zero_spills(stride_ty, shared, split, tmp_path):
    sig = {
        "Values": "*bf16",
        "Positions": "*fp32" if shared else "*i64",
        "Frequencies": "*fp32",
        "ROW_STRIDE": stride_ty,
        "HEAD_STRIDE": stride_ty,
        "OFFSET": stride_ty,
    }
    constexprs = {"SIGN": 1, "SHARED_ANGLES": shared, "SPLIT_ANGLES": split}
    if shared:
        sig["Angles"] = "*fp32"
    else:
        constexprs["Angles"] = None
    _compile_sm120_and_check_spills(
        _rotate,
        signature=sig,
        constexprs=constexprs,
        tmp_path=tmp_path,
        tag=f"rotate_{stride_ty}_sh{int(shared)}_sp{int(split)}",
    )


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="PTX compilation disabled under TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("stride_ty", ["i32", "i64"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("heads_per_cta", [4, 8])
def test_sm120_ptx_rotate_grouped_int64_and_zero_spills(stride_ty, split, heads_per_cta, tmp_path):
    _compile_sm120_and_check_spills(
        _rotate_grouped,
        signature={
            "Values": "*bf16",
            "Angles": "*fp32",
            "ROW_STRIDE": stride_ty,
            "HEAD_STRIDE": stride_ty,
            "OFFSET": stride_ty,
            "HEADS": "i32",
        },
        constexprs={"SIGN": -1, "SPLIT_ANGLES": split, "HEADS_PER_CTA": heads_per_cta},
        tmp_path=tmp_path,
        tag=f"rotate_grouped_{stride_ty}_sp{int(split)}_h{heads_per_cta}",
    )


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_interpreted_rotary_kernels_preserve_exact_semantics(split, inverse):
    torch.manual_seed(1234)
    rotary = CompressedRotary(_sample_config(), "cpu")
    freqs = rotary.frequencies[True]
    positions = torch.tensor([-5, 0, 7, 1234, 65537], dtype=torch.int64)
    rows = positions.numel()

    angles_op = PreparedRotaryAngles(positions, freqs, split=split)
    got_angles = angles_op()
    expected_angles = _reference_angles(positions, freqs, split=split)
    torch.testing.assert_close(got_angles, expected_angles, rtol=1e-5, atol=1e-5)

    cos = got_angles[:, :32] if split else got_angles[:, :, 0]
    sin = got_angles[:, 32:] if split else got_angles[:, :, 1]

    for shape in ((rows, 96), (rows, 3, 128), (rows, 5, 128), (rows, 8, 96)):
        x_f32 = torch.randn(shape, dtype=torch.float32)
        expected_f32 = _reference_rotate(x_f32, cos, sin, inverse=inverse)
        got_f32 = x_f32.clone()
        angles_op.apply(got_f32, inverse=inverse)
        torch.testing.assert_close(got_f32, expected_f32, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got_f32[..., :-64], x_f32[..., :-64], rtol=0, atol=0)

        x = torch.randn(shape, dtype=torch.bfloat16)
        expected = _reference_rotate(x, cos, sin, inverse=inverse)
        got = x.clone()
        angles_op.apply(got, inverse=inverse)
        # Triton CPU interpreter truncates fp32->bf16 (up to 1 bf16 ULP vs RNE).
        torch.testing.assert_close(got, expected, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(got[..., :-64], x[..., :-64], rtol=0, atol=0)

    padded = torch.randn((rows, 6, 160), dtype=torch.float32)
    view = padded[:, :5, :128]
    expected_view = _reference_rotate(view, cos, sin, inverse=inverse)
    angles_op.apply(view, inverse=inverse)
    torch.testing.assert_close(view, expected_view, rtol=1e-6, atol=1e-6)

    pos_clamped = positions.clamp_min(0)
    x_direct = torch.randn((rows, 4, 128), dtype=torch.float32)
    expected_direct = _reference_rotate(x_direct, cos, sin, inverse=inverse)
    got_direct = x_direct.clone()
    rotary.apply(got_direct, pos_clamped, compressed=True, inverse=inverse)
    torch.testing.assert_close(got_direct, expected_direct, rtol=1e-6, atol=1e-6)
