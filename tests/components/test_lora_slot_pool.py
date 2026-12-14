# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for submission selection, local LoRA arithmetic and projection ownership."""

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import runtime_core_pb2 as p
from hyperflare_recipes.components import linear, lora_slot_pool as lora
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import PreAllReduceSteeringHook, TEXT_FORWARD_GRAPH_KINDS


BF16 = torch.bfloat16
CPU = torch.device("cpu")


def _pool(rank=8, tokens=65, dtype=BF16, slots=2, capacity=4):
    cfg = lora.LoraSlotPoolConfig(slots, rank, tokens, dtype)
    return lora.LoraSlotPool(cfg, capacity=capacity, device=CPU)


def test_submission_parameters_cover_only_text_and_do_not_round_selectors():
    pool = _pool(capacity=6, slots=64)
    inputs = {name: {} for name in (*TEXT_FORWARD_GRAPH_KINDS, "init", "vision", "snapshot", "restore")}
    declarations = pool.inputs.bind(inputs)
    assert [(d["name"], d["default_value"]) for d in declarations] == [("lora_slot", -1.0), ("lora_scale", 1.0)]
    buffers = pool.inputs.buffers()
    for kind, bindings in inputs.items():
        if kind not in TEXT_FORWARD_GRAPH_KINDS:
            assert not bindings
            continue
        assert set(bindings) == set(buffers) == {"lora_slots", "lora_scales"}
        for name, binding in bindings.items():
            assert (binding["source"], binding["indexing"], binding["parameter"]) == (
                p.CORE_PARAMETER, p.SUBMISSION_ROW, name[:-1],
            )
            assert buffers[name].shape == (6,) and buffers[name].dtype == torch.float32
    buffers["lora_slots"].copy_(torch.tensor([0, 63, -1, 64, 1.5, -0.5]))
    buffers["lora_scales"].copy_(torch.tensor([0.5, -2, 1, 1, 1, 1]))
    ids, scales = pool.gather_token_metadata(torch.tensor([1, 0, 1, 2, 3, 4, 5, -1, 6, 0], dtype=torch.int32),
                                            torch.arange(10) < 9)
    assert ids.dtype == torch.int32 and scales.dtype == torch.float32
    assert ids.tolist() == [63, 0, 63, -1, -1, -1, -1, -1, -1, -1]
    assert scales.tolist() == [-2.0, 0.5, -2.0, 0, 0, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("slot_idx", [0, 2])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_single_scale_selects_only_live_rows_and_clears_tail(slot_idx, index_dtype):
    pool = _pool(tokens=10, slots=3)
    proj = pool.add_projection("o_proj", 8, 8)
    identity = torch.eye(8, dtype=BF16)
    proj.load_slot(slot_idx, identity, identity)
    pool.gather_from_steering_scale(torch.ones(1), torch.zeros(10, dtype=index_dtype), slot_idx=slot_idx)
    requests = torch.tensor([2, 0, 1, 3, -1, 4, 2, 2], dtype=index_dtype)
    scales = torch.tensor([0., -0., 0.25, -0.5])
    ids, gathered = pool.gather_from_steering_scale(scales, requests, torch.arange(8) != 6, slot_idx=slot_idx)
    assert ids.data_ptr() == pool.slot_indices.data_ptr() and gathered.data_ptr() == pool.lora_scales.data_ptr()
    assert ids.dtype == torch.int32 and gathered.dtype == torch.float32
    assert ids.tolist() == [slot_idx, -1, -1, slot_idx, -1, -1, -1, slot_idx]
    expected = torch.tensor([0.25, 0., 0., -0.5, 0., 0., 0., 0.25])
    assert torch.equal(gathered.view(torch.int32), expected.view(torch.int32))
    assert pool.slot_indices[8:].eq(-1).all() and pool.lora_scales[8:].view(torch.int32).eq(0).all()
    assert scales[1].signbit()
    x = torch.full((8, 8), 4., dtype=BF16)
    x[ids < 0] = float("nan")
    output = torch.full_like(x, -0.0)
    output.view(torch.int16)[:, 1] = 0x7FC1
    output[ids >= 0] = 0
    original = output.clone()
    assert proj(x, output) is output
    assert torch.equal(output[ids < 0].view(torch.int16), original[ids < 0].view(torch.int16))
    torch.testing.assert_close(output[ids >= 0].float(), 4 * expected[ids >= 0, None].expand(-1, 8))
    for empty in (torch.empty(0), torch.tensor([-0., 0.])):
        ids, gathered = pool.gather_from_steering_scale(empty, requests, slot_idx=slot_idx)
        assert ids.eq(-1).all() and gathered.view(torch.int32).eq(0).all()
        version = output._version
        assert proj(x, output) is output and output._version == version
    pool.gather_from_steering_scale(scales, requests[:0])
    assert pool.slot_indices.eq(-1).all() and pool.lora_scales.eq(0).all()


def test_single_scale_rejects_invalid_metadata_before_mutation():
    pool = _pool(tokens=2)
    scale = torch.ones(2)
    rows = torch.arange(2)
    mask = torch.ones(2, dtype=torch.bool)
    pool.gather_from_steering_scale(scale, rows, slot_idx=1)
    for s, r, valid, slot in (
        (scale, rows, mask, -1), (scale, rows, mask, 2), (scale, rows, mask, True),
        (scale[None], rows, mask, 0), (scale.half(), rows, mask, 0), (scale.to("meta"), rows, mask, 0),
        (scale, rows[:, None], mask, 0), (scale, rows.float(), mask, 0), (scale, rows.to("meta"), mask, 0),
        (scale, torch.arange(3), None, 0), (scale, rows, rows, 0), (scale, rows, mask[:1], 0),
        (scale, rows, mask[None], 0), (scale, rows, mask.to("meta"), 0),
    ):
        with pytest.raises(ValueError):
            pool.gather_from_steering_scale(s, r, valid, slot_idx=slot)
        assert pool.slot_indices.eq(1).all() and pool.lora_scales.eq(1).all()


def test_single_scale_fake_and_fullgraph_reference():
    from torch._subclasses.fake_tensor import FakeTensorMode

    def forward(scales, rows, valid, source, output):
        pool.gather_from_steering_scale(scales, rows, valid, slot_idx=1)
        return proj(source, output)

    with FakeTensorMode():
        pool = _pool(rank=2, tokens=4)
        proj = pool.add_projection("down_proj", 2, 2)
        out = torch.empty(3, 2)
        assert forward(torch.empty(2), torch.arange(3), torch.empty(3, dtype=torch.bool), torch.empty(3, 2), out) is out
    pool = _pool(rank=2, tokens=4)
    proj = pool.add_projection("down_proj", 2, 2)
    proj.load_slot(1, torch.eye(2, dtype=BF16), torch.eye(2, dtype=BF16))
    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    scales = torch.tensor([-0., 0.5])
    for _ in range(2):
        output = torch.ones(3, 2)
        result = compiled(scales, torch.tensor([0, 1, 1]), torch.tensor([True, True, False]), torch.ones(3, 2), output)
        assert result is output
        torch.testing.assert_close(output[:2], (1 + scales[:, None]).expand(-1, 2))
        assert output[2].eq(1).all()
        scales.copy_(scales.flip(0))


@pytest.mark.parametrize("dtype", [BF16, torch.float16])
@pytest.mark.parametrize("rows,rank", [(5, 8), (65, 8), (5, 32)])
def test_cpu_reference_keeps_disabled_bits_and_avoids_disabled_writes(dtype, rows, rank):
    pool = _pool(rank=rank, dtype=dtype)
    proj = pool.add_projection("q", 8, 8)
    a = torch.eye(8, dtype=dtype)
    proj.load_slot(0, a, a)
    pool.inputs.lora_slots.copy_(torch.tensor([0, -1, 0, 1]))
    pool.inputs.lora_scales.copy_(torch.tensor([0.25, 1.0, -0.0, 1.0]))
    requests = torch.arange(rows) % 4
    pool.gather_token_metadata(requests)
    x = torch.full((rows, 8), float("nan"), dtype=dtype)
    x[::4] = 4.0
    before = torch.full((rows, 8), -0.0, dtype=dtype)
    before[1::4].view(torch.int16).fill_(0x7FC1)
    base = before.clone()
    assert proj(x, base) is base
    assert base[::4].eq(1).all()
    assert torch.equal(base.view(torch.int16)[requests != 0], before.view(torch.int16)[requests != 0])
    pool.inputs.lora_scales.zero_()
    pool.gather_token_metadata(requests)
    version = base._version
    assert proj(x, base) is base and base._version == version
    with pytest.raises(ValueError, match="overlap"):
        proj(x, x)


@pytest.mark.parametrize("cuda_flag", [False, True])
def test_projection_rejects_distinct_overlapping_views(cuda_flag):
    class CudaView(torch.Tensor):
        is_cuda = True

    proj = _pool().add_projection("q", 8, 8)
    storage = torch.arange(24, dtype=BF16).view(3, 8)
    x = storage[:-1]
    if cuda_flag:
        x = x.as_subclass(CudaView)
    with pytest.raises(ValueError, match="overlap read-only inputs"):
        proj(x, storage[1:])


def test_rounding_boundary_and_shorter_batches_never_use_stale_tail():
    pool = _pool()
    proj = pool.add_projection("v", 8, 8)
    a = torch.zeros((1, 8), dtype=BF16)
    a[0, :2] = 1
    proj.load_slot(0, a, torch.ones_like(a))
    pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 0, 1
    x = torch.zeros(65, 8, dtype=BF16)
    x[:, 0], x[:, 1] = 1.0, 1 / 512
    pool.gather_token_metadata(torch.zeros(65, dtype=torch.int64))
    assert proj(x, torch.full_like(x, -1)).eq(0).all()
    assert proj(x[:64], torch.full_like(x[:64], -1)).eq(0).all()
    pool.gather_token_metadata(torch.tensor([0]))
    short = proj(x[:2], torch.full_like(x[:2], -1))
    assert short[0].eq(0).all() and short[1].eq(-1).all()
    pool.gather_token_metadata(torch.empty(0, dtype=torch.int32))
    empty = x[:0].clone()
    assert proj(x[:0], empty) is empty
    with pytest.raises(ValueError, match="capacity"):
        pool.gather_token_metadata(torch.arange(66))


@pytest.mark.parametrize("slots,rank,tokens", [(0, 1, 1), (65, 1, 1), (1, 0, 1), (1, 129, 1), (1, 1, 0)])
def test_invalid_pool_capacity(slots, rank, tokens):
    with pytest.raises(ValueError):
        _pool(slots=slots, rank=rank, tokens=tokens)


@pytest.mark.parametrize("single_scale", [False, True])
@pytest.mark.parametrize("rows,rank,dtype,expected", [
    (1, 4, torch.float16, "fused"), (64, 16, BF16, "fused"), (65, 16, BF16, "sgmv"),
    (1, 32, BF16, "sgmv"), (64, 32, BF16, "sgmv"), (65, 128, BF16, "sgmv"),
    (1, 24, BF16, "reference"), (65, 16, torch.float16, "reference"), (65, 4, BF16, "reference"),
])
def test_dispatch_uses_shared_rn_storage_and_inplace_abi(monkeypatch, rows, rank, dtype, expected, single_scale):
    calls = []

    def check(x, a, b, y, ids, scales):
        assert x.shape == (rows, 8) and y.shape == (rows, 16)
        assert a.shape == (2, rank, 8) and b.shape == (2, rank, 16)
        assert a.data_ptr() == proj.lora_a.data_ptr() and b.data_ptr() == proj.lora_b.data_ptr()
        assert y.data_ptr() == output.data_ptr()
        assert x.dtype == a.dtype == b.dtype == y.dtype == dtype
        assert ids.shape == scales.shape == (rows,) and ids.dtype == torch.int32 and scales.dtype == torch.float32
        assert all(t.is_contiguous() for t in (x, a, b, y, ids, scales))
        assert torch.equal(ids, torch.where(requests == 0, 1, -1))
        assert torch.equal(scales, torch.where(requests == 0, 0.5, 0.0))
        # Independently evaluate the selected rows through the kernel's argument list.
        live = (ids >= 0) & (scales != 0)
        y[live] += ((x[live].float() @ a[1].float().T @ b[1].float()) * scales[live, None]).to(dtype)

    def fused_lora_slot_epilogue(base_out, x, lora_a, lora_b, slot_indices, lora_scales, *, out=None, use_pdl=None):
        assert out is base_out and use_pdl is None and rank in (4, 8, 16)
        check(x, lora_a, lora_b, base_out, slot_indices, lora_scales)
        calls.append("fused")
        return out

    def lora_sgmv_add(x, a_weights, b_weights, y, slot_ids, scales, *, intermediate=None, b_layout="nr", plan=None):
        assert b_layout == "rn" and plan is None and y.dtype == BF16
        assert intermediate.dtype == torch.float32 and intermediate.is_contiguous()
        assert intermediate.shape == (pool.config.max_tokens, rank)
        assert intermediate.data_ptr() == pool.intermediate.data_ptr()
        check(x, a_weights, b_weights, y, slot_ids, scales)
        calls.append("sgmv")
        return y

    def is_supported(device):
        return device == CPU

    monkeypatch.setattr(lora, "_try_import_fi426_slot_epilogue", lambda: SimpleNamespace(
        is_supported=is_supported, fused_lora_slot_epilogue=fused_lora_slot_epilogue))
    monkeypatch.setattr(lora, "_try_import_fi274_lora_sgmv", lambda: SimpleNamespace(
        is_supported=is_supported, lora_sgmv_add=lora_sgmv_add))
    pool = _pool(rank, dtype=dtype)
    proj = pool.add_projection("qkv", 8, 16)
    proj.load_slot(1, torch.ones((2, 8), dtype=dtype), torch.ones((2, 16), dtype=dtype))
    pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 1, 0.5
    requests = torch.arange(rows) % 2
    if single_scale:
        pool.gather_from_steering_scale(torch.tensor([0.5, -0.0]), requests, slot_idx=1)
    else:
        pool.gather_token_metadata(requests)
    output = torch.ones(rows, 16, dtype=dtype)
    source = torch.ones(rows, 8, dtype=dtype)
    for repeat in (1, 2):
        assert proj(source, output) is output
        assert output[::2].eq(1 + repeat * 8).all() and output[1::2].eq(1).all()
    assert calls == ([] if expected == "reference" else [expected, expected])


@pytest.mark.parametrize("unsupported", [
    "x", "base_out", "lora_a", "lora_b", "tokens", "stride_a", "stride_b", "unaligned_stride",
    "in_features", "out_features",
])
def test_sgmv_unsupported_views_and_geometry_use_rounded_reference(monkeypatch, unsupported):
    def reject_launch(**kwargs):
        pytest.fail("unsupported SGMV layout reached FlashInfer")

    sgmv = SimpleNamespace(is_supported=lambda device: device == CPU, lora_sgmv_add=reject_launch)
    monkeypatch.setattr(lora, "_try_import_fi274_lora_sgmv", lambda: sgmv)
    # Reduce the launch limits rather than allocating a billion rows or millions of columns.
    if unsupported == "tokens":
        monkeypatch.setattr(lora, "_SGMV_MAX_TOKENS", 1)
    elif unsupported == "in_features":
        monkeypatch.setattr(lora, "_SGMV_MAX_IN_FEATURES", 8)
    elif unsupported == "out_features":
        monkeypatch.setattr(lora, "_SGMV_MAX_OUT_FEATURES", 8)
    pool = _pool(rank=32, tokens=2, slots=1)
    proj = pool.add_projection("q", 16, 16)
    a = torch.zeros(1, 16, dtype=BF16)
    a[0, :2] = 1
    proj.load_slot(0, a, torch.ones_like(a))
    pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 0, 1
    pool.gather_token_metadata(torch.tensor([0, -1]))

    def unaligned(tensor):
        view = torch.empty(tensor.numel() + 1, dtype=BF16)[1:].view_as(tensor)
        assert view.is_contiguous() and view.data_ptr() % 4 == 2
        return view.copy_(tensor)

    x = torch.zeros(2, 16, dtype=BF16)
    x[:, 0], x[:, 1] = 1, 1 / 512
    base_out = torch.full_like(x, -1)
    if unsupported == "x":
        x = unaligned(x)
    elif unsupported == "base_out":
        base_out = unaligned(base_out)
    elif unsupported in ("lora_a", "lora_b"):
        setattr(proj, unsupported, unaligned(getattr(proj, unsupported)))
    elif unsupported in ("stride_a", "stride_b", "unaligned_stride"):
        # A singleton slot admits an arbitrary outer stride without allocating the gap.
        weights = proj.lora_b if unsupported == "stride_b" else proj.lora_a
        stride = weights.stride(0) + 1 if unsupported == "unaligned_stride" else (1 << 61) + 2
        weights.as_strided_(weights.shape, (stride, *weights.stride()[1:]))
    assert proj(x, base_out) is base_out
    assert base_out[0].eq(0).all() and base_out[1].eq(-1).all()


def test_device_gate_rejects_both_optional_kernels(monkeypatch):
    unavailable = SimpleNamespace(is_supported=lambda device: False)
    monkeypatch.setattr(lora, "_try_import_fi426_slot_epilogue", lambda: unavailable)
    monkeypatch.setattr(lora, "_try_import_fi274_lora_sgmv", lambda: unavailable)
    pool = _pool()
    proj = pool.add_projection("v", 8, 8)
    proj.load_slot(0, torch.eye(8, dtype=BF16), torch.eye(8, dtype=BF16))
    pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 0, 1
    pool.gather_token_metadata(torch.zeros(65, dtype=torch.int32))
    for rows in (64, 65):
        x = torch.ones(rows, 8, dtype=BF16)
        assert torch.equal(proj(x, torch.zeros_like(x)), x)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("single_scale", [False, True])
def test_row_sharded_deltas_fold_into_the_only_reduction(world_size, single_scale):
    gen = torch.Generator().manual_seed(213)
    x = torch.randint(-3, 4, (5, 32), generator=gen).float()
    weight = torch.randint(-3, 4, (12, 32), generator=gen).float()
    a = torch.randint(-2, 3, (4, 32), generator=gen).to(BF16)
    b = torch.randint(-2, 3, (12, 4), generator=gen).to(BF16)
    scales = torch.tensor([0.5, -1.0, 0.0, 0.25, 0.5])
    partials = []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        first, last = shard.partition(32)
        pool = _pool(capacity=5)
        hook = pool.add_projection("down_proj", last - first, 12)
        hook.load_slot(0, a, b, shard=shard, parallel="row", b_layout="nr")
        if single_scale:
            pool.gather_from_steering_scale(scales, torch.arange(5))
        else:
            pool.inputs.lora_slots.fill_(0)
            pool.inputs.lora_scales.copy_(scales)
            pool.gather_token_metadata(torch.arange(5))
        local = x[:, first:last]
        partial = local @ weight[:, first:last].T
        assert hook(local, partial) is partial
        expected_local = local @ (weight[:, first:last].T) + scales[:, None] * (
            local @ a[:, first:last].float().T @ b.float().T)
        torch.testing.assert_close(partial, expected_local, rtol=0, atol=0)
        partials.append(partial)
    # No separate reduction of shrink products: only the updated outputs cross ranks.
    expected = x @ weight.T + scales[:, None] * (x @ a.float().T @ b.float().T)
    torch.testing.assert_close(sum(partials), expected, rtol=0, atol=0)


@pytest.mark.parametrize("widths", [(16, 8, 8), (12, 12)])
def test_column_sharded_packed_targets_do_not_mix_ranks(widths):
    gen = torch.Generator().manual_seed(37)
    factors = [(torch.randn(i + 1, 8, generator=gen).to(BF16),
                torch.randn(width, i + 1, generator=gen).to(BF16)) for i, width in enumerate(widths)]
    x = torch.randn(3, 8, generator=gen)
    columns = []
    for rank in range(2):
        pool = _pool()
        hook = pool.add_projection("packed", 8, sum(widths) // 2)
        hook.load_packed_slot(1, factors, shard=TensorParallelShard(rank, 2), b_layout="nr")
        pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 1, 0.5
        pool.gather_token_metadata(torch.zeros(3, dtype=torch.int64))
        local = hook(x, torch.zeros(3, sum(widths) // 2))
        columns.append(local.split([w // 2 for w in widths], dim=1))
    for i, (a, b) in enumerate(factors):
        actual = torch.cat([local[i] for local in columns], dim=1)
        shrink = (x @ a.float().T).bfloat16().float()
        expected = 0.5 * (shrink @ b.float().T)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("replace_earlier", [False, True])
@pytest.mark.parametrize("source", ["lora_a", "lora_b"])
@pytest.mark.parametrize("side", [0, 1])
def test_pool_rejects_cross_projection_alias_before_writing(replace_earlier, source, side):
    pool = _pool()
    q = pool.add_projection("q", 8, 8)
    v = pool.add_projection("v", 8, 8)
    eye = torch.eye(8, dtype=BF16)
    pool.load_slot(0, {"q": (eye, 2 * eye), "v": (3 * eye, 4 * eye)})
    tensors = [t for p in (q, v) for t in (p.lora_a, p.lora_b, p.loaded)]
    before = [t.clone() for t in tensors]
    factors = {"q": (-eye, -eye)} if replace_earlier else {}
    alias = getattr(q, source)[0]
    factors["v"] = (alias, eye) if side == 0 else (eye, alias)
    with pytest.raises(ValueError, match="alias"):
        pool.load_slot(0, factors)
    for tensor, original in zip(tensors, before, strict=True):
        assert torch.equal(tensor, original)


def test_inactive_slot_replacement_keeps_addresses_and_rejects_partial_loads():
    pool = _pool()
    q = pool.add_projection("q", 8, 8)
    v = pool.add_projection("v", 8, 8)

    def addresses():
        return tuple(t.data_ptr() for proj in (q, v) for t in (
            proj.lora_a, proj.lora_b, proj.loaded, proj.slot_indices, proj.lora_scales,
        ))

    initial = addresses()
    a = torch.eye(8, dtype=BF16)
    pool.load_slot(0, {"q": (a, a), "v": (a, -a)})
    pool.load_slot(1, {"q": (a, a * 2), "v": (a, a)})
    pool.inputs.lora_slots[:2].copy_(torch.tensor([1.0, 0.0]))
    pool.inputs.lora_scales.fill_(1.0)
    x = torch.ones(2, 8, dtype=BF16)

    def project(hook):
        pool.gather_token_metadata(torch.arange(2))
        return hook(x, torch.zeros_like(x))

    assert torch.equal(project(q), torch.stack((x[0] * 2, x[1])))
    with pytest.raises(ValueError, match="output width"):
        pool.load_slot(1, {"q": (a, -a), "v": (a, a[:, :3])})
    with pytest.raises(ValueError, match="index"):
        q.clear_slot(-1)
    with pytest.raises(ValueError, match="index"):
        v.load_slot(2, a, a)
    with pytest.raises(ValueError, match="alias"):
        q.load_slot(1, q.lora_a[0], a)
    assert project(q)[0].eq(2).all()
    pool.load_slot(1, {"q": (a[:1], a[:1] * 3)})
    assert torch.equal(project(q)[0], a[0] * 3)
    assert torch.equal(project(v), torch.stack((x[0] * 0, -x[1])))
    pool.clear_slot(1)
    x[0].fill_(float("nan"))
    assert project(q)[0].eq(0).all() and project(q)[1].eq(1).all()
    assert addresses() == initial


@pytest.mark.parametrize("kind", ["unquantized", "quantized", "grouped", "swiglu"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("steering", [False, True])
def test_projection_updates_the_callers_local_destination(monkeypatch, kind, enabled, steering):
    # Construct real b12x queries and plans. Replace only GPU tuning and the base GEMM.
    requests, finalizers = [], []
    monkeypatch.setattr(linear, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(linear, "register_finalizer", lambda session, fn, **kw: finalizers.append(fn))
    k, n = 64, 128
    source = torch.ones(3, k, dtype=BF16)
    source[:, 0] = 2
    weight = torch.ones(n, k, dtype=BF16)
    activation = "identity"
    if kind == "swiglu":
        activation = "swiglu_bf16"
        source = torch.cat((torch.full_like(source, 0.5), source), dim=1)
    if kind in ("quantized", "swiglu"):
        # Both packed E2M1 nibbles encode +1, with unit block and global scales.
        weight = linear.blockscaled.NVFP4LinearWeight(
            torch.full((n, k // 2), 0x22, dtype=torch.uint8), torch.ones(512).to(torch.float8_e4m3fn),
            torch.ones(1), "multiplier", k, n, torch.ones(1),
        )
    elif kind == "grouped":
        weight = GroupedLinearWeights(parts=weight.chunk(2), widths=(n // 2, n // 2))

    def mm(x, w, *, out, plan, **kwargs):
        if kind == "swiglu":
            gate, up = x.chunk(2, dim=-1)
            x = torch.nn.functional.silu(gate) * up
        if isinstance(w, linear.blockscaled.NVFP4LinearWeight):
            w = (w.values & 0xF).repeat_interleave(2, dim=1).to(BF16) * 0.5
        return torch.mm(x, w.T, out=out)

    monkeypatch.setattr(linear.bf16_gemv, "mm", mm)
    monkeypatch.setattr(linear.blockscaled, "mm", mm)
    pool = _pool()
    hook = pool.add_projection("local", k, n)
    hook.load_slot(0, torch.eye(k, dtype=BF16)[:1], torch.full((1, n), 4, dtype=BF16))
    pool.inputs.lora_slots[0], pool.inputs.lora_scales[0] = 0, 0.5
    pool.gather_token_metadata(torch.tensor([0, -1, 0]))
    bound = torch.zeros(3, n, dtype=BF16)
    steer = PreAllReduceSteeringHook(
        (torch.eye(n)[:1], torch.eye(k)[:1], 2.0, torch.ones(n)), torch.tensor([[1.], [0.], [0.5]]),
    )
    proj = linear.prepare_projection(source, weight, bound, session=None, name="local", workspace=None,
                                     source_activation=activation, lora_hook=hook if enabled else None,
                                     steering_hook=steer if steering else None)
    actual_input = source if kind != "swiglu" else torch.nn.functional.silu(source[:, :k]) * source[:, k:]
    expected = actual_input.sum(dim=1, keepdim=True).expand(-1, n).clone()
    if enabled:
        expected[::2] += actual_input[::2, :1] * 2
    if steering:
        scaled = expected.float()
        scaled[:, 0] -= torch.tensor([2., 0., 1.]) * actual_input[:, 0].float()
        expected = (scaled * torch.tensor([[2.], [1.], [1.5]])).to(BF16)
    destination = bound if kind == "grouped" else torch.empty_like(bound)
    assert proj(source, output=destination) is destination
    torch.testing.assert_close(destination, expected, rtol=0, atol=0)
    if destination is not bound:
        assert not bound.count_nonzero()
    if kind == "quantized" and (enabled or steering):
        with pytest.raises(ValueError, match=r"prequantized=True.*LoRA or steering hooks"):
            proj(source, output=destination, prequantized=True)
    if kind == "grouped":
        proj.functional(session=None)
        torch.testing.assert_close(proj(source), expected, rtol=0, atol=0)


def test_preencoded_rows_cannot_silently_substitute_an_unused_source():
    hook = _pool().add_projection("output", 64, 128)
    with pytest.raises(ValueError, match="original projection input"):
        linear.QuantizedProjection(None, None, None, session=None, name="output", encoded=object(), lora_hook=hook)


def test_steering_rejects_preencoded_and_unsupported_fp8_projections():
    from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight

    hook = PreAllReduceSteeringHook(torch.eye(4)[:1], read_basis=torch.ones(1, 4))
    with pytest.raises(ValueError, match="original projection input"):
        linear.QuantizedProjection(None, None, None, session=None, name="output", encoded=object(), steering_hook=hook)
    for weight in (BlockFP8Weight(values=torch.empty(2, 2), scales=torch.empty(1, 1)),
                   TensorFP8Weight(packed=object(), input_scale=torch.ones(1))):
        with pytest.raises(ValueError, match="steering requires"):
            linear.prepare_projection(None, weight, None, session=None, name="output", workspace=None, steering_hook=hook)


@pytest.mark.parametrize("rank,round_shrink", [(4, False), (31, False), (128, True)])
def test_masked_reference_compiles_offline(rank, round_shrink):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(fn=lora._reference_add_kernel, signature={
        "X": "*bf16", "A": "*bf16", "B": "*bf16", "Y": "*bf16", "Slots": "*i32", "Scales": "*fp32",
        "stride_x": "i32", "stride_k": "i32", "stride_y": "i32",
    }, constexprs={"K": 136, "N": 1032, "R": rank, "ROUND_SHRINK": round_shrink,
                   "BLOCK_R": triton.next_power_of_2(rank), "BLOCK_D": min(256, 8192 // triton.next_power_of_2(rank))})
    assert triton.compile(src, target=GPUTarget("cuda", 120, 32)).asm["ptx"]


def test_sgmv_dispatch_traces_under_fake_tensor_mode_and_protects_loaded_intermediate(monkeypatch):
    from types import SimpleNamespace
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode

    fake_sgmv = SimpleNamespace(is_supported=lambda _dev: True, lora_sgmv_add=lambda **_kw: None)
    monkeypatch.setattr(lora, "_try_import_fi274_lora_sgmv", lambda: fake_sgmv)
    pool = _pool(slots=2, rank=32, tokens=128)
    proj = pool.add_projection("proj", 32, 32)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fx = mode.from_tensor(torch.zeros(70, 32, dtype=BF16))
        fy = mode.from_tensor(torch.zeros(70, 32, dtype=BF16))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = proj(fx, fy)
        assert out is fy
        assert not any("data_ptr" in str(w.message) for w in caught)
    # Overlapping loaded or intermediate storage must be rejected.
    bad_y = proj.intermediate.view(torch.bfloat16)[:8, :32]
    with pytest.raises(ValueError, match="overlap"):
        proj(torch.zeros(8, 32, dtype=BF16), bad_y)
    pool2 = _pool(slots=4, rank=2, tokens=8)
    proj2 = pool2.add_projection("tiny", 1, 1)
    loaded_view = torch.empty(0, dtype=BF16).set_(proj2.loaded.untyped_storage(), 0, (1, 1), (1, 1))
    with pytest.raises(ValueError, match="alias"):
        proj2.load_slot(0, loaded_view, torch.zeros(1, 1, dtype=BF16))
    with pytest.raises(ValueError, match="alias"):
        pool2.load_slot(0, {"tiny": (loaded_view, torch.zeros(1, 1, dtype=BF16))})
    with pytest.raises(ValueError, match="overlap"):
        proj2(torch.zeros(1, 1, dtype=BF16), loaded_view)


def test_gather_from_steering_scale_disables_nonfinite_values():
    pool = _pool(slots=2, rank=4, tokens=8)
    proj = pool.add_projection("q", 4, 4)
    proj.load_slot(0, torch.eye(4, dtype=BF16), torch.eye(4, dtype=BF16))
    scales = torch.tensor([0.5, 0.0, -0.0, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    req_rows = torch.arange(len(scales), dtype=torch.int32)
    ids, gathered = pool.gather_from_steering_scale(scales, req_rows, slot_idx=0)
    assert ids.tolist() == [0, -1, -1, -1, -1, -1]
    assert gathered.tolist() == [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    x = torch.ones(len(scales), 4, dtype=BF16)
    before = torch.full((len(scales), 4), -0.0, dtype=BF16)
    before[3].view(torch.int16)[0] = 0x7FC1
    out = before.clone()
    proj(x, out)
    assert out[0].eq(0.5).all()
    assert torch.equal(out[1:].view(torch.int16), before[1:].view(torch.int16))


def test_parallel_and_overlap_launchers_reject_steering_and_lora_hooks():
    from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
    from hyperflare_recipes.recipes.glm53.mla import QueryChain
    from ignition.preparation.scratch import ScratchArena

    hook = lambda src, out: out  # noqa: E731
    arena = object.__new__(ScratchArena)
    stub_quant = object.__new__(linear.QuantizedProjection)
    stub_quant.bias = None
    stub_quant.lora_hook = None
    stub_quant.steering_hook = hook
    stub_quant.encoded = None
    assert not linear.ParallelProjections.supports(stub_quant)
    with pytest.raises(ValueError, match="steering hooks"):
        linear.ParallelProjections(stub_quant, stub_quant, session=None, workspace=None)
    with pytest.raises(ValueError, match="steering hooks"):
        ConcurrentProjectionChain((stub_quant,), parallel_plans=(object(),), session=None, workspace=arena)
    with pytest.raises(ValueError, match="steering hooks"):
        QueryChain(stub_quant, None, None, None, None, session=None, workspace=None, parallel_plans=())
    stub_quant.steering_hook = None
    stub_quant.lora_hook = hook
    with pytest.raises(ValueError, match="LoRA or steering hooks"):
        ConcurrentProjectionChain((stub_quant,), parallel_plans=(object(),), session=None, workspace=arena)
    with pytest.raises(ValueError, match="LoRA or steering hooks"):
        QueryChain(stub_quant, None, None, None, None, session=None, workspace=None, parallel_plans=())
