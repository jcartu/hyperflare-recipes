# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Profile sidecars, submission-row composition and offline steering compilation."""

import hashlib
import json

import pytest
from safetensors.torch import save_file
import torch

from torch._subclasses.fake_tensor import FakeTensorMode

from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from hyperflare_recipes.components import linear, steering as st
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import steering as ds
from hyperflare_recipes.recipes.glm53 import steering as glm
from hyperflare_recipes.recipes.qwen38 import steering as qw


CPU = torch.device("cpu")


def _tokens(profiles, scales, profiles_2=None, scales_2=None):
    return st.SteeringTokenMetadata(
        torch.tensor(profiles, dtype=torch.int32), torch.tensor(scales, dtype=torch.float32),
        None if profiles_2 is None else torch.tensor(profiles_2, dtype=torch.int32),
        None if scales_2 is None else torch.tensor(scales_2, dtype=torch.float32),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [1, 2])
def test_single_profile_explicit_mutation_and_default_copy(dtype, rank):
    basis = torch.eye(5)[:rank]
    x = torch.arange(30, dtype=dtype).view(6, 5)[::2]
    x[0, 0] = -0.0
    x[0].view(torch.int16)[2] = 0x7FC1
    original = x.clone()
    scales = torch.tensor([[-0.0], [0.5], [1.0]])
    gain = torch.tensor([0.0, 0.5, 0.0, 0.0, -0.5])
    expected = original[1:].to(torch.float32, copy=True)
    expected[:, :rank] *= 1.0 - scales[1:] * 0.75
    expected *= 1.0 + scales[1:] * gain
    if rank == 1:
        basis = basis[0]
    copied = st.project_subspace_steering(x, basis, 0.75, scales, gain_delta=gain)
    assert copied.data_ptr() != x.data_ptr()
    assert torch.equal(original.view(torch.int16), x.view(torch.int16))
    out = st.project_subspace_steering(x, basis, 0.75, scales, gain_delta=gain, inplace=True)
    assert out is x and torch.equal(out.view(torch.int16), copied.view(torch.int16))
    assert torch.equal(out[0].view(torch.int16), original[0].view(torch.int16))
    torch.testing.assert_close(out[1:], expected.to(dtype), rtol=0, atol=0)
    version = out._version
    st.project_subspace_steering(out, basis, 1.0, torch.zeros_like(scales), gain_delta=gain)
    assert out._version == version
    assert st.project_subspace_steering(out, basis, 0.0, scales, inplace=False).data_ptr() != out.data_ptr()


@pytest.mark.parametrize("dtype,rank,strength,with_gain,inplace", [
    (torch.float32, 3, 0.75, True, True),
    (torch.bfloat16, 3, 0.75, False, True),
    (torch.bfloat16, 3, 0.75, True, False),
    (torch.float16, 2, 0.75, True, False),
    (torch.float32, 1, 0.0, True, False),
])
def test_fixed_shape_steering_preserves_disabled_bits(monkeypatch, dtype, rank, strength, with_gain, inplace):
    # Select the CUDA fallback while all tensor operations still run on CPU storage.
    class CudaView(torch.Tensor):
        is_cuda = True

    def forbid_nonzero(*args, **kwargs):
        pytest.fail("steering must not compact rows during capture")

    basis = torch.eye(4)[:rank]
    scales = torch.tensor([[0.0], [0.5], [-0.0], [1.0]])
    gain = torch.tensor([0.25, -0.5, 0.5, 0.0]) if with_gain else None
    x = torch.arange(32, dtype=dtype).view(8, 4)[::2]
    x[0].fill_(-0.0)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    x[2].view(bits)[0] = {torch.float32: 0x7FC12345, torch.bfloat16: 0x7FC1, torch.float16: 0x7E41}[dtype]
    original = x.clone()
    expected = st.project_subspace_steering(x, basis, strength, scales, gain_delta=gain, inplace=False)
    x = x.as_subclass(CudaView)
    monkeypatch.setattr(torch, "nonzero", forbid_nonzero)
    result = st.project_subspace_steering(x, basis, strength, scales, gain_delta=gain, inplace=inplace)
    assert (result is x) == inplace
    assert torch.equal(result[1::2].view(bits), expected[1::2].view(bits))
    assert torch.equal(result[::2].view(bits), original[::2].view(bits))
    if not inplace:
        assert torch.equal(x.view(bits), original.view(bits))


@pytest.mark.parametrize("rank", [1, 2, 3, 5])
@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("strength_kind", ["float", "scalar", "vector"])
@pytest.mark.parametrize("gain", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_read_and_write_projection(rank, asymmetric, strength_kind, gain, inplace):
    gen = torch.Generator().manual_seed(375)
    basis = torch.linalg.qr(torch.randn(7, rank, generator=gen)).Q.T.contiguous()
    output = torch.randn(10, 7, generator=gen)[::2]
    output[0].fill_(-0.0)
    output[3].view(torch.int32)[0] = 0x7FC12345
    original = output.clone()
    read = torch.randn(5, 11, generator=gen) if asymmetric else original
    directions = 3 * torch.randn(rank, 11, generator=gen) if asymmetric else basis
    scale = torch.tensor([[-0.0], [0.25], [-0.5], [0.0], [1.0]])
    strength = {"float": 0.75, "scalar": torch.tensor([0.75]),
                "vector": torch.arange(1, 2 * rank + 1).float()[::2] / 4}[strength_kind]
    delta = torch.linspace(-0.2, 0.3, 7) if gain else None
    expected = original.clone()
    for i in (1, 2, 4):
        for r in range(rank):
            factor = strength[r] if strength_kind == "vector" else strength
            expected[i] -= (scale[i] * factor * torch.dot(read[i], directions[r])) * basis[r]
        if gain:
            expected[i] *= 1.0 + scale[i] * delta
    result = st.project_subspace_steering(
        output, basis[0] if rank == 1 else basis, strength, scale, gain_delta=delta,
        read_input=read if asymmetric else None,
        read_basis=(directions[0] if rank == 1 else directions) if asymmetric else None, inplace=inplace,
    )
    assert (result is output) == inplace
    torch.testing.assert_close(result[[1, 2, 4]], expected[[1, 2, 4]], atol=1e-5, rtol=1e-5)
    assert torch.equal(result[[0, 3]].view(torch.int32), original[[0, 3]].view(torch.int32))
    if not inplace:
        assert torch.equal(output.view(torch.int32), original.view(torch.int32))


@pytest.mark.parametrize("dtype,bits,payload", [
    (torch.float32, torch.int32, 0x7FC03456), (torch.bfloat16, torch.int16, 0x7FC1),
    (torch.float16, torch.int16, 0x7E22),
])
@pytest.mark.parametrize("inplace", [True, False])
def test_asymmetric_fixed_shape_fallback(monkeypatch, dtype, bits, payload, inplace):
    class CudaView(torch.Tensor):
        is_cuda = True

    x = torch.ones(3, 5, dtype=dtype).as_subclass(CudaView)
    x[0].fill_(-0.0)
    x[1].view(bits)[1] = payload
    original = x.clone()
    monkeypatch.setattr(torch, "nonzero", lambda *a, **kw: pytest.fail("dynamic row count"))
    result = st.project_subspace_steering(
        x, torch.eye(5)[:3], torch.tensor([0.25, 0.5, 1.0]), torch.tensor([[0.0], [-0.0], [0.5]]),
        read_input=torch.ones(3, 2, dtype=dtype), read_basis=torch.full((3, 2), 2.0),
        gain_delta=torch.ones(5), inplace=inplace,
    )
    assert torch.equal(result[:2].view(bits), original[:2].view(bits))
    assert torch.equal(result[2], torch.tensor([0.75, 0, -1.5, 1.5, 1.5], dtype=dtype))
    if not inplace:
        assert torch.equal(x.view(bits), original.view(bits))


def test_asymmetric_operand_contract_and_aliases():
    storage = torch.arange(16).float().view(4, 4)
    x = storage[1:]
    b = torch.eye(4)[:2]
    u = 2 * b
    scales = torch.ones(3, 1)
    original = storage.clone()
    for h, read in ((x, None), (None, u), (x[:2], u), (x[:, :2], u), (x.long(), u),
                    (x, u[:1]), (x, u[0]), (x, u.long()), (x, u.to("meta")), (x.to("meta"), u)):
        with pytest.raises(ValueError, match="read_"):
            st.project_subspace_steering(x, b, 1, scales, read_input=h, read_basis=read)
    for strength in (torch.tensor(1.0), torch.ones(2, 1), torch.ones(2).half()):
        with pytest.raises(ValueError, match="strength"):
            st.project_subspace_steering(x, b, strength, scales)
    with pytest.raises(ValueError, match="same device"):
        st.project_subspace_steering(x, b, torch.ones(2, device="meta"), scales)
    for alias in (storage[:-1], x.view_as(x)):
        with pytest.raises(ValueError, match="overlap"):
            st.project_subspace_steering(x, b, 1, scales, read_input=alias, read_basis=u, inplace=True)
    copied = st.project_subspace_steering(x, b, 1, scales, read_input=storage[:-1], read_basis=u, inplace=False)
    torch.testing.assert_close(copied, x - storage[:-1] @ u.T @ b)
    assert torch.equal(storage, original)
    expected = x - x @ u.T @ b
    assert st.project_subspace_steering(x, b, 1, scales, read_input=x, read_basis=u, inplace=True) is x
    torch.testing.assert_close(x, expected)


def test_asymmetric_fake_and_fullgraph_preserve_dynamic_scales():
    def project(x, h, b, u, strength, scales):
        return st.project_subspace_steering(x, b, strength, scales, read_input=h, read_basis=u, inplace=True)

    with FakeTensorMode():
        x = torch.empty(4, 7)
        for strength in (torch.empty(1), torch.empty(3)):
            assert project(x, torch.empty(4, 5), torch.empty(3, 7), torch.empty(3, 5), strength, torch.empty(4, 1)) is x
    compiled = torch.compile(project, backend="eager", fullgraph=True)
    scales = torch.tensor([[0.0], [1.0]])
    strength = torch.tensor([0.25, 0.5, 1.0])
    for _ in range(2):
        x = torch.ones(2, 4)
        expected = x.clone()
        expected[:, :3] -= scales * strength * 6
        assert compiled(x, torch.ones(2, 6), torch.eye(4)[:3], torch.ones(3, 6), strength, scales) is x
        torch.testing.assert_close(x, expected)
        scales.copy_(1 - scales)
        strength.mul_(2)
    # The same compiled call must still reject shifted rows with the same shapes and strides.
    shared = torch.arange(18).float()
    before = shared.clone()
    with pytest.raises(ValueError, match="overlap"):
        compiled(shared[:8].view(2, 4), shared[:12].view(2, 6), torch.eye(4)[:3], torch.ones(3, 6), strength, scales)
    assert torch.equal(shared, before)


@pytest.mark.parametrize("secondary", [False, True])
def test_submission_buffers_and_packed_selection(secondary):
    submissions = st.SteeringSubmissionInputs.allocate(4, CPU, secondary=secondary)
    graphs = {kind: {} for kind in (*st.TEXT_FORWARD_GRAPH_KINDS, "snapshot", "restore", "init", "vision")}
    parameters = submissions.bind(graphs)
    names = ["steering_profile", "steering_scale"]
    if secondary:
        names.extend(("steering_profile_2", "steering_scale_2"))
    assert [entry["name"] for entry in parameters] == names
    buffers = submissions.buffers()
    for kind, bindings in graphs.items():
        if kind not in st.TEXT_FORWARD_GRAPH_KINDS:
            assert not bindings
            continue
        assert set(bindings) == set(buffers)
        assert [v["parameter"] for v in bindings.values()] == names
        for name, binding in bindings.items():
            assert (binding["source"], binding["indexing"]) == (p.CORE_PARAMETER, p.SUBMISSION_ROW)
            assert buffers[name].dtype == torch.float32 and buffers[name].shape == (4,)
    submissions.steering_profiles.copy_(torch.tensor([63, 0, 1.5, -1]))
    submissions.steering_scales.copy_(torch.tensor([0.25, 0.5, 1, 1]))
    if secondary:
        submissions.steering_profiles_2.copy_(torch.tensor([-1, 2, 3, 64]))
        submissions.steering_scales_2.fill_(1.0)
    tokens = submissions.gather_token_metadata(torch.tensor([1, 0, 1, 2, 3, -1, 4, 1]), torch.arange(8) < 7)
    assert tokens.profile.dtype == torch.int32 and tokens.scale.dtype == torch.float32
    assert tokens.profile.tolist() == [0, 63, 0, -1, -1, -1, -1, -1]
    assert tokens.scale.tolist() == [0.5, 0.25, 0.5, 0, 0, 0, 0, 0]
    if secondary:
        assert tokens.profile_2.tolist() == [2, -1, 2, 3, -1, -1, -1, -1]
        assert tokens.scale_2.tolist() == [1, 0, 1, 1, 0, 0, 0, 0]
    else:
        assert tokens.profile_2 is tokens.scale_2 is None


def test_named_layer_bank_composes_against_original_row_and_can_be_replaced(tmp_path):
    path = tmp_path / "profiles.safetensors"
    eye = torch.eye(4)
    basis = torch.stack((eye[:2], eye[2:], torch.zeros_like(eye[:2])))
    save_file({"layers.5.basis": basis, "profile_ranks": torch.tensor([1, 2, 0], dtype=torch.int32)},
              path, metadata={"profile_names": json.dumps(["first", "last", "reserved"])})
    bank = st.BasisBank.load(path, CPU, layer=5)
    assert bank.profile_names == ("first", "last", "reserved")
    addresses = (bank.basis.data_ptr(), bank.profile_ranks.data_ptr())
    x = torch.tensor([[2., 4., 8., 16.]]).repeat(5, 1)
    tokens = _tokens([0, -1, 1, 2, 99], [0.5, 1, 0, 1, 1], [1, 0, 1, 2, -1], [0.25, 1, 0, 1, 1])
    expected = x.clone()
    expected[0] = torch.tensor([1., 4., 6., 12.])
    expected[1, 0] = 0
    copied = bank.project(x, tokens, inplace=False)
    assert copied.data_ptr() != x.data_ptr() and x[0, 0] == 2
    assert torch.equal(copied, expected)
    assert st.project_subspace_steering(x, bank, 1.0, tokens, inplace=True) is x
    assert torch.equal(x, expected)

    # Non-orthogonal profiles distinguish a sum of two projections from serial subtraction.
    bank.load_profile(2, torch.tensor([[0.6, 0.8, 0., 0.]]))
    pair = _tokens([0], [1], [2], [1])
    row = torch.tensor([[1., 0., 2., 3.]])
    torch.testing.assert_close(bank.project(row, pair), torch.tensor([[-0.36, -0.48, 2., 3.]]))
    bank.clear_profile(2)
    assert addresses == (bank.basis.data_ptr(), bank.profile_ranks.data_ptr())
    assert bank.profile_ranks.tolist() == [1, 2, 0]
    assert bank.project(row, pair)[0, 0] == 0.0


def test_disabled_bank_is_bit_exact_without_any_write():
    bank = st.BasisBank(torch.eye(6)[None, :3])
    x = torch.full((4, 6), -0.0, dtype=torch.bfloat16)
    x.view(torch.int16)[:, 0].fill_(0x7FC1)
    before = x.clone()
    tokens = _tokens([-1, 0, 0, 1], [1, 0, -0., 1], [0, -1, 9, 0], [-0., 1, 1, 0])
    version = x._version
    assert bank.project(x, tokens) is x and x._version == version
    assert torch.equal(x.view(torch.int16), before.view(torch.int16))
    with pytest.raises(ValueError, match="pair"):
        bank.project(x, _tokens([0] * 4, [1] * 4, [0] * 4))
    with pytest.raises(ValueError, match="per-token profiles"):
        st.project_subspace_steering(x, bank, 1.0, torch.ones(4, 1))
    assert x._version == version


def test_single_layer_sidecar_and_recipe_bank_opt_in(tmp_path):
    basis = torch.eye(4)[:2]
    path = tmp_path / "one.safetensors"
    save_file({"layers.0.basis": basis, "layers.0.strength": torch.tensor(0.5)}, path)
    bank = st.BasisBank.load(path, CPU, layer=0)
    assert bank.basis.shape == (1, 2, 4) and bank.profile_ranks.tolist() == [2]
    tokens = _tokens([0, 0], [0.5, 0])
    expected = torch.tensor([[0.75, 0.75, 1., 1.], [1., 1., 1., 1.]])
    for recipe in (glm, qw):
        legacy = recipe.SteeringSidecar.load(path, CPU, hidden_size=4).layers[0]
        src = torch.ones_like(expected)
        assert torch.equal(recipe.steer_attention(src, legacy, tokens.scale[:, None]), expected)
        assert src.eq(1).all()
        layer = recipe.LayerSteering(1.0, bank)
        assert recipe.steer_attention(src, layer, tokens) is src
        assert torch.equal(src, expected)
    layer = ds.LayerSteering(torch.tensor([1.0]), bank, torch.ones(4))
    assert torch.equal(ds.steer_shared_expert(torch.ones_like(expected), layer, tokens), expected)
    assert torch.equal(ds.steer_attention(torch.ones_like(expected), layer, tokens), expected * (1 + tokens.scale[:, None]))


def test_bank_validation_is_atomic_and_rejects_ambiguous_names(tmp_path):
    basis = torch.eye(5)[None, :3].repeat(2, 1, 1)
    bank = st.BasisBank(basis)
    for invalid in (torch.full((1, 5), float("nan")), torch.ones(1, 5), torch.eye(5)[:4], basis[0, :1].repeat(2, 1)):
        with pytest.raises(ValueError):
            bank.load_profile(0, invalid)
    assert torch.equal(bank.basis, basis) and bank.profile_ranks.tolist() == [3, 3]
    with pytest.raises(ValueError, match="profile index"):
        bank.clear_profile(-1)
    with pytest.raises(ValueError, match="64"):
        st.BasisBank(basis[:1].expand(65, -1, -1))
    with pytest.raises(ValueError, match="profile_ranks"):
        st.BasisBank(basis, torch.tensor([3, 4]))
    path = tmp_path / "bad.safetensors"
    save_file({"basis": basis}, path, metadata={"profile_names": '["a", "a"]'})
    with pytest.raises(ValueError, match="profile_names"):
        st.BasisBank.load(path, CPU)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("with_gain", [True, False])
@pytest.mark.parametrize("two_profiles", [False, True])
def test_input_nullspace_before_four_way_sum(monkeypatch, tmp_path, rank, with_gain, two_profiles):
    # Only the hardware GEMM and its tuning submission are replaced. Keep the prepared projection's call path.
    monkeypatch.setattr(linear, "declare", lambda session, batch: None)

    def mm(source, weight, *, out, plan, bias):
        assert bias is None
        return torch.mm(source, weight.T, out=out)

    monkeypatch.setattr(linear.bf16_gemv, "mm", mm)
    gen = torch.Generator().manual_seed(644)
    h = torch.randn(6, 64, generator=gen)
    weight = torch.randn(16, 64, generator=gen) * 0.25
    v = torch.linalg.qr(torch.randn(64, 4, generator=gen)).Q
    write = torch.linalg.qr(torch.randn(2, 16, rank, generator=gen)).Q.transpose(1, 2).contiguous()
    read = (write @ weight) @ (torch.eye(64) - v @ v.T)
    strengths = torch.tensor([[0.25, 1., 0.5], [1.25, 0.75, 2.]])[:, :rank].contiguous()
    delta = torch.linspace(-0.2, 0.4, 16) if with_gain else None
    scale = torch.tensor([0., 1., -0., 0.25, 0.75, -0.5])
    secondary = torch.tensor([0., 0.5, -0., 1., -0.25, 0.])
    path = tmp_path / "directions.safetensors"
    if two_profiles:
        save_file({"basis": write, "read_basis": read, "profile_strengths": strengths}, path)
        metadata = _tokens([0] * 6, scale.tolist(), [1] * 6, secondary.tolist())
    else:
        tensors = {"layers.0.basis": write[0], "layers.0.read_basis": read[0], "layers.0.strength": strengths[0]}
        if with_gain:
            tensors["layers.0.attn_row_gain"] = 1 + delta
        save_file(tensors, path)
        metadata = scale[:, None]

    expected = h @ weight.T
    expected -= (scale[:, None] * (h @ read[0].T) * strengths[0]) @ write[0]
    if two_profiles:
        expected -= (secondary[:, None] * (h @ read[1].T) * strengths[1]) @ write[1]
    if with_gain:
        gain_scale = scale + secondary if two_profiles else scale
        expected *= 1 + gain_scale[:, None] * delta

    direct, prepared = [], []
    for p_rank in range(4):
        shard = TensorParallelShard(rank=p_rank, world_size=4)
        start, end = shard.partition(64)
        source, local = h[:, start:end], weight[:, start:end].contiguous()
        partial = source @ local.T
        if two_profiles:
            bank = st.BasisBank.load(path, CPU, shard=shard)
            hook = st.PreAllReduceSteeringHook(bank, gain_delta=delta)
        else:
            layer = st.SteeringSidecarV2.load(path, CPU, hidden_size=16, read_size=64, shard=shard).layers[0]
            hook = st.PreAllReduceSteeringHook(layer)
        assert hook(source, partial, metadata) is partial
        direct.append(partial)
        hook.set_token_scale(metadata)
        destination = torch.empty_like(partial)
        proj = linear.prepare_projection(source, local, destination, session=None, name="o_proj",
                                         workspace=None, steering_hook=hook)
        assert proj(source) is destination
        prepared.append(destination)
        hook.clear_token_scale()
        with pytest.raises(ValueError, match="token scale"):
            hook(source, destination)
    for partials in (direct, prepared):
        torch.testing.assert_close(sum(partials), expected, atol=1e-5, rtol=1e-5)


def test_bank_mixed_profiles_read_original_and_apply_gain_once():
    basis = torch.eye(4).view(2, 2, 4)
    read = torch.tensor([[[2., 2.], [3., 3.]], [[4., 4.], [5., 5.]]])
    strengths = torch.tensor([[1., 2.], [3., 4.]])
    bank = st.BasisBank(basis, torch.tensor([1, 2]), read_basis=read, profile_strengths=strengths)
    tokens = _tokens([1, -1, 0], [1, 1, 0.5], [0, 1, 99], [0.5, 0.25, 1])
    out = torch.ones(3, 4)
    result = st.project_subspace_steering(out, bank, 0.5, tokens, read_input=torch.ones(3, 2),
                                          gain_delta=torch.ones(4), inplace=False)
    expected = torch.tensor([[0., 1., -11., -19.], [1., 1., -2., -4.], [0., 1., 1., 1.]])
    torch.testing.assert_close(result, expected * torch.tensor([[2.5], [1.25], [1.5]]))
    assert out.eq(1).all()


def _declared_tensors(value):
    declaration = declare_weights({"steering": value}, components={"steering": "steering"})
    return {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}


@pytest.mark.parametrize("recipe", [ds, glm, qw])
def test_v2_loader_matches_recipe_sidecars(tmp_path, recipe):
    path = tmp_path / "legacy.safetensors"
    if recipe is ds:
        tensors = {"layers.1.direction": torch.eye(6)[0].bfloat16(), "layers.1.alpha": torch.tensor(0.5),
                   "layers.1.attn_row_gain": torch.linspace(0.5, 1.5, 6).bfloat16()}
    else:
        tensors = {"layers.1.basis": torch.eye(6)[:2].bfloat16(), "layers.1.strength": torch.tensor(0.5)}
    save_file(tensors, path)
    legacy = recipe.SteeringSidecar.load(path, CPU, hidden_size=6, layer_count=2)
    loaded = st.SteeringSidecarV2.load(path, CPU, hidden_size=6, layer_count=2)
    assert loaded.sha256 == legacy.sha256 == hashlib.sha256(path.read_bytes()).digest()
    layer = loaded.layers[1]
    assert layer.read_basis is None and type(layer.strength) is float
    x = torch.arange(18).view(3, 6).float()
    scale = torch.tensor([[-0.0], [0.5], [1.0]])
    expected = recipe.steer_attention(x, legacy.layers[1], scale)
    torch.testing.assert_close(st.steer_layer_v2(x, layer, scale, inplace=False), expected, atol=0, rtol=0)
    torch.testing.assert_close(st.PreAllReduceSteeringHook(layer, scale)(torch.ones(3, 8), x), expected)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_v2_sharded_directions_gain_and_weight_discovery(tmp_path, rank):
    path = tmp_path / "sharded.safetensors"
    write = torch.eye(6)[:rank]
    read = torch.arange(rank * 16).view(rank, 16).bfloat16()
    strength = torch.arange(1, rank + 1).float() * 0.25
    gain = torch.linspace(0.5, 1.5, 6)
    tensors = {"layers.4.read_basis": read[0] if rank == 1 else read, "layers.4.strength": strength,
               "layers.4.attn_row_gain": gain, "layers.2.basis": torch.zeros(2, 6), "layers.2.alpha": torch.tensor(0.)}
    if rank == 1:
        tensors["layers.4.direction"] = write[0]
    else:
        tensors["layers.4.basis"] = write
    save_file(tensors, path)
    loaded = st.SteeringSidecarV2.load(path, CPU, hidden_size=6, read_size=16, shard=TensorParallelShard(1, 4))
    layer = loaded.layers[4]
    assert set(_declared_tensors(loaded)) == {
        "steering.layers[2].basis", "steering.layers[4].basis", "steering.layers[4].read_basis",
        "steering.layers[4].strength", "steering.layers[4].attention_gain_delta",
    }
    assert all(t.dtype == torch.float32 and t.is_contiguous() for t in _declared_tensors(loaded).values())
    torch.testing.assert_close(layer.read_basis, read[:, 4:8].float())
    torch.testing.assert_close(layer.basis, write)
    torch.testing.assert_close(layer.strength, strength)
    torch.testing.assert_close(layer.attention_gain_delta, gain - 1)
    h, y, scale = torch.ones(2, 4), torch.ones(2, 6), torch.tensor([[1.0], [0.0]])
    expected = (y - (scale * (h @ read[:, 4:8].float().T) * strength) @ write) * (1 + scale * (gain - 1))
    torch.testing.assert_close(st.steer_layer_v2(y, layer, scale, read_input=h), expected)


@pytest.mark.parametrize("override,error", [
    ({"direction": torch.ones(4)}, "exactly one of basis"), ({"basis": None}, "exactly one of basis"),
    ({"alpha": torch.tensor(1.)}, "exactly one of strength"), ({"strength": None}, "exactly one of strength"),
    ({"basis": torch.eye(4)}, "rank"), ({"basis": torch.ones(2, 4)}, "unit-norm"),
    ({"basis": torch.eye(4)[:1].repeat(2, 1)}, "orthogonal"), ({"basis": torch.zeros(2, 4)}, "positive-strength"),
    ({"basis": torch.eye(4)[:2].half()}, "basis"), ({"basis": None, "direction": torch.zeros(4)}, "unit-norm"),
    ({"strength": torch.tensor([0., 0.])}, "positive-strength"), ({"strength": torch.tensor([-1., 1.])}, "nonnegative"),
    ({"strength": torch.tensor(float("inf"))}, "finite"), ({"strength": torch.ones(3)}, "strength"),
    ({"strength": torch.ones(2).bfloat16()}, "strength"), ({"read_basis": torch.ones(1, 8)}, "read_basis"),
    ({"read_basis": torch.ones(8)}, "read_basis"), ({"read_basis": torch.ones(2, 7)}, "input width"),
    ({"read_basis": torch.full((2, 8), float("nan"))}, "finite"), ({"attn_row_gain": torch.ones(5)}, "gain"),
    ({"attn_row_gain": torch.full((4,), float("inf"))}, "finite"), ({"unknown": torch.zeros(2)}, "unexpected"),
    ({"basis": torch.diag(torch.tensor([0., 1., 0., 0.]))[:2], "strength": torch.tensor([1., 0.])}, "positive-strength"),
])
def test_v2_invalid_layer(tmp_path, override, error):
    path = tmp_path / "invalid.safetensors"
    tensors = {"basis": torch.eye(4)[:2], "strength": torch.tensor(1.), **override}
    save_file({f"layers.0.{key}": value for key, value in tensors.items() if value is not None}, path)
    with pytest.raises(ValueError, match=error):
        st.SteeringSidecarV2.load(path, CPU, hidden_size=4, read_size=8, shard=TensorParallelShard(1, 4))


@pytest.mark.parametrize("site,width,pre", [
    ("pre_o_proj", 8, True), ("post_o_proj", 8, False), (None, 8, False), (None, 16, True),
])
def test_v2_read_site_controls_sharding_and_dot_product(tmp_path, site, width, pre):
    path = tmp_path / "sites.safetensors"
    read = torch.arange(2 * width).reshape(2, width).float()
    basis = torch.eye(2, 8)
    strength = torch.tensor([0.5, 0.25])
    save_file({"layers.0.basis": basis, "layers.0.strength": strength, "layers.0.read_basis": read,
               "layers.1.basis": basis[:1].clone(), "layers.1.strength": torch.tensor(1.0)},
              path, metadata={} if site is None else {"read_site": site})
    shard = TensorParallelShard(1, 4)
    shared = st.SteeringSidecarV2.load(path, CPU, hidden_size=8, shard=shard)
    recipe = glm.SteeringSidecar.load(path, CPU, hidden_size=8)
    for sidecar in (shared, recipe):
        assert sidecar.layers[0].is_pre_o_proj is pre
        assert sidecar.layers[1].read_site == "post_o_proj" and not sidecar.layers[1].is_pre_o_proj
    start, end = shard.partition(width)
    expected_read = read[:, start:end] if pre else read
    local = recipe.layers[0].read_basis_for_projection(shard, row_shard=False, expected_width=expected_read.size(1))
    torch.testing.assert_close(local, expected_read)
    torch.testing.assert_close(shared.layers[0].read_basis, expected_read)
    output = torch.arange(16).view(2, 8).float()
    scales = torch.tensor([[1.], [0.5]])
    h = torch.full((2, width), 2.)
    src = h[:, start:end] if pre else output
    expected = output - ((src @ expected_read.T) * scales * strength) @ basis
    result = st.steer_layer_v2(output, shared.layers[0], scales, read_input=src if pre else None, inplace=False)
    torch.testing.assert_close(result, expected)
    if pre:
        with pytest.raises(ValueError, match="read_input"):
            glm.steer_attention(output, recipe.layers[0], scales)
        expected = output - ((h @ read.T) * scales * strength) @ basis
    torch.testing.assert_close(glm.steer_attention(output, recipe.layers[0], scales, read_input=h if pre else None),
                               expected)


@pytest.mark.parametrize("loader", [st.SteeringSidecarV2, glm.SteeringSidecar])
@pytest.mark.parametrize("site,read,strength,error", [
    ("unrecognized", None, torch.ones(1), "read_site"),
    ("unknown", torch.ones(1, 8), torch.ones(1), "read_site"),
    ("post_o_proj", torch.ones(1, 16), torch.ones(1), "input width"),
    ("pre_o_proj", torch.ones(1, 0), torch.ones(1), "input width"),
    ("pre_o_proj", torch.ones(8), torch.ones(1), "read_basis"),
    ("pre_o_proj", torch.ones(2, 8), torch.ones(1), "read_basis"),
    ("pre_o_proj", torch.ones(1, 8).half(), torch.ones(1), "read_basis"),
    ("pre_o_proj", torch.full((1, 8), float("inf")), torch.ones(1), "finite"),
    ("pre_o_proj", None, torch.tensor([float("nan")]), "finite"),
    ("pre_o_proj", None, torch.tensor([-0.1]), "negative-strength"),
    ("pre_o_proj", None, torch.tensor([2.01]), "2.0"),
    ("pre_o_proj", None, torch.ones(2), "strength"),
    ("pre_o_proj", None, torch.ones(1, dtype=torch.bfloat16), "strength"),
])
def test_v2_invalid_sidecar_fields(tmp_path, loader, site, read, strength, error):
    path = tmp_path / "malformed.safetensors"
    tensors = {"layers.0.basis": torch.eye(1, 8), "layers.0.strength": strength}
    if read is not None:
        tensors["layers.0.read_basis"] = read
    save_file(tensors, path, metadata={"read_site": site})
    with pytest.raises(ValueError, match=error):
        loader.load(path, CPU, hidden_size=8)


def test_glm53_read_operand_rejects_missing_wrong_width_or_strided_columns():
    basis = torch.eye(2, 4)
    shard = TensorParallelShard(2, 4)
    for read, row_shard, width in ((None, False, 2), (torch.ones(2, 8), False, 8),
                                   (torch.ones(2, 8), True, 2), (torch.ones(2, 16)[:, ::2], False, 2)):
        layer = glm.LayerSteering(1., basis, read, "pre_o_proj")
        with pytest.raises(ValueError, match="read_basis"):
            layer.read_basis_for_projection(shard, row_shard=row_shard, expected_width=width)


@pytest.mark.parametrize("index,width,rank", [(0, 8192, 3), (3, 16384, 2)])
def test_glm53_tp4_input_nullspace_head_and_row_partitions(tmp_path, index, width, rank):
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer

    gen = torch.Generator().manual_seed(436 + index)
    basis = torch.linalg.qr(torch.randn(4096, rank, generator=gen)).Q.T.contiguous()
    weight = torch.randn(4096, width, generator=gen).mul_(0.5 / width**0.5)
    v = torch.linalg.qr(torch.randn(width, 3, generator=gen)).Q
    # Apply the nullspace projector without constructing a [width, width] matrix.
    folded = basis @ weight
    read = folded - (folded @ v) @ v.T
    strength = torch.tensor([0.5, 1.25, 1.75])[:rank]
    path = tmp_path / "folded.safetensors"
    save_file({f"layers.{index}.basis": basis, f"layers.{index}.strength": strength,
               f"layers.{index}.read_basis": read}, path, metadata={"read_site": "pre_o_proj"})
    layer = glm.SteeringSidecar.load(path, CPU, hidden_size=4096, layer_count=45).layers[index]
    assert layer.read_basis_for_projection(TensorParallelShard(0, 1), row_shard=False,
                                           expected_width=width) is layer.read_basis
    h = torch.randn(8, width, generator=gen)
    scale = torch.tensor([0., 0.25, 1., 0.5, -0., 0.125, 0.75, 1.])[:, None]
    expected = h @ weight.T - (scale * (h @ read.T) * strength) @ basis
    heads, rows = [], []
    for p in range(4):
        shard = TensorParallelShard(p, 4)
        start, end = shard.partition(width)
        local = layer.read_basis_for_projection(shard, row_shard=False, expected_width=width // 4)
        assert local.stride() == (width, 1) and local.storage_offset() == start
        assert local.untyped_storage().data_ptr() == layer.read_basis.untyped_storage().data_ptr()
        hook = st.PreAllReduceSteeringHook(layer.basis, read_basis=local, strength=layer.strength)
        src = h[:, start:end]
        partial = src @ weight[:, start:end].T
        disabled = partial[::4].clone()
        heads.append(hook(src, partial, scale))
        assert torch.equal(partial[::4].view(torch.int32), disabled.view(torch.int32))

        start, end = shard.partition(len(h))
        row_hook = layer.projection_hook(shard, row_shard=True, expected_width=width)
        assert row_hook.read_basis is layer.read_basis
        src = h[start:end]
        rows.append(row_hook(src, src @ weight.T, scale[start:end]))

    decoder = object.__new__(PreparedGlmLayer)
    decoder.steering = layer
    for result in (sum(heads), torch.cat(rows)):
        assert decoder._apply_attention_steering(result, scale) is result
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        decoder._apply_attention_steering(expected, None)


def test_v2_rejects_empty_or_out_of_range_layer_sets(tmp_path):
    path = tmp_path / "invalid.safetensors"
    save_file({}, path)
    with pytest.raises(ValueError, match="no layer"):
        st.SteeringSidecarV2.load(path, CPU, hidden_size=4)
    save_file({"layers.2.basis": torch.eye(4)[:1], "layers.2.strength": torch.tensor(1.0)}, path)
    with pytest.raises(ValueError, match="outside"):
        st.SteeringSidecarV2.load(path, CPU, hidden_size=4, layer_count=2)


def test_bank_sharded_load_replacement_and_atomic_validation(tmp_path):
    path = tmp_path / "bank.safetensors"
    write = torch.eye(5)[:3].repeat(2, 1, 1)
    read = torch.arange(2 * 3 * 16).reshape(2, 3, 16).bfloat16()
    strengths = torch.tensor([[0.25, -0.5, 2.0], [1.0, 0.0, 3.0]])
    save_file({"layers.2.basis": write, "layers.2.read_basis": read, "profile_strengths": strengths}, path)
    bank = st.BasisBank.load(path, CPU, layer=2, shard=TensorParallelShard(2, 4))
    torch.testing.assert_close(bank.basis, write)
    torch.testing.assert_close(bank.read_basis, read[:, :, 8:12].float())
    torch.testing.assert_close(bank.profile_strengths, strengths)
    views = _declared_tensors(bank)
    assert set(views) == {"steering.basis", "steering.profile_ranks", "steering.read_basis", "steering.profile_strengths"}
    pointers = {k: v.data_ptr() for k, v in views.items()}
    before = {k: v.clone() for k, v in views.items()}
    replacement = torch.eye(5)[3:]
    local = torch.full((2, 4), 7.0)
    for bad_read, bad_strength in (
        (None, None), (local[:1], None), (local[:, :3], None), (local * float("inf"), None),
        (local, torch.ones(1)), (local, torch.tensor([1.0, float("nan")])), (local, float("inf")),
        (local, float("nan")), (local, bank.basis[0, 0, :2]),
    ):
        with pytest.raises(ValueError):
            bank.load_profile(0, replacement, read_basis=bad_read, strengths=bad_strength)
        for name, value in _declared_tensors(bank).items():
            assert value.data_ptr() == pointers[name] and torch.equal(value, before[name])
    for weights, expected in ((None, [1., 1., 0.]), (0.5, [0.5, 0.5, 0.]), (torch.tensor([0., 2.]), [0., 2., 0.])):
        bank.load_profile(0, replacement, read_basis=local, strengths=weights)
        torch.testing.assert_close(bank.basis[0, :2], replacement)
        torch.testing.assert_close(bank.read_basis[0, :2], local)
        assert bank.profile_strengths[0].tolist() == expected
        assert bank.profile_ranks.tolist() == [2, 3]
        assert not bank.basis[0, 2].any() and not bank.read_basis[0, 2].any()
    bank.clear_profile(0)
    for name, value in _declared_tensors(bank).items():
        assert value.data_ptr() == pointers[name] and not value[0].any()
        assert torch.equal(value[1], before[name][1])


@pytest.mark.parametrize("key,values,expected", [
    ("profile_strengths", [2., 3.], [[2., 2., 2.], [3., 3., 3.]]),
    ("strength", [1., 2., 3.], [[1., 2., 3.], [1., 2., 3.]]),
    ("alpha", 0.25, [[0.25] * 3] * 2),
])
def test_bank_strength_broadcast(tmp_path, key, values, expected):
    path = tmp_path / "profiles.safetensors"
    basis = torch.eye(4)[:3].repeat(2, 1, 1)
    save_file({"basis": basis, key: torch.tensor(values, dtype=torch.bfloat16)}, path)
    bank = st.BasisBank.load(path, CPU)
    torch.testing.assert_close(bank.profile_strengths, torch.tensor(expected))
    output = torch.ones(2, 4)
    bank.project(output, _tokens([0, 1], [1, 1]), strength=0.5)
    torch.testing.assert_close(output[:, :3], 1 - 0.5 * torch.tensor(expected))
    assert output[:, -1].eq(1).all()


@pytest.mark.parametrize("key", ["strength", "alpha"])
@pytest.mark.parametrize("value", [
    torch.tensor(float("nan")),
    torch.tensor(float("inf"), dtype=torch.bfloat16),
    torch.tensor(float("-inf")),
    torch.tensor(1.0, dtype=torch.float64),
    torch.tensor(1, dtype=torch.int64),
])
def test_bank_rejects_invalid_scalar_strength(tmp_path, key, value):
    path = tmp_path / "invalid_strength.safetensors"
    save_file({"layers.0.basis": torch.eye(4)[:2], f"layers.0.{key}": value}, path)
    with pytest.raises(ValueError, match="profile_strengths"):
        st.BasisBank.load(path, CPU, layer=0)


def test_bank_input_validation_and_no_disabled_writes():
    basis = torch.eye(4)[:2].unsqueeze(0)
    read = torch.full((1, 2, 4), 2.)
    for bad in (read[..., :0], read[:, :1], read.half(), read * float("nan")):
        with pytest.raises(ValueError, match="read_basis"):
            st.BasisBank(basis, read_basis=bad)
    for bad in (torch.ones(1, 3), torch.ones(2), torch.tensor([float("inf")])):
        with pytest.raises(ValueError, match="profile_strengths"):
            st.BasisBank(basis, profile_strengths=bad)
    bank = st.BasisBank(basis, read_basis=read)
    symmetric = st.BasisBank(basis)
    tokens = _tokens([-1, 0, 0], [1, 0, -0.0])
    storage = torch.full((4, 4), -0.0)
    x = storage[1:]
    x[0].view(torch.int32)[1] = 0x7FC01234
    before = x.clone()
    version = x._version
    for invalid in (None, torch.ones(3, 8)[:, ::2], torch.ones(3, 5), storage[:-1]):
        with pytest.raises(ValueError, match="read_input"):
            bank.project(x, tokens, read_input=invalid)
    with pytest.raises(ValueError, match="read_input"):
        symmetric.project(x, tokens, read_input=x)
    with pytest.raises(ValueError, match="read_basis"):
        symmetric.load_profile(0, basis[0], read_basis=read[0])
    assert bank.project(x, tokens, read_input=x) is x and x._version == version
    assert torch.equal(x.view(torch.int32), before.view(torch.int32))


def test_bank_fullgraph_and_fake_profile_selection():
    def project(output, source, ids, scales):
        return bank.project(output, st.SteeringTokenMetadata(ids, scales), read_input=source)

    with FakeTensorMode():
        bank = st.BasisBank(torch.eye(4)[:2].repeat(2, 1, 1), read_basis=torch.ones(2, 2, 5))
        x = torch.empty(3, 4)
        assert project(x, torch.empty(3, 5), torch.empty(3, dtype=torch.int32), torch.empty(3)) is x
    bank = st.BasisBank(torch.eye(4).view(2, 2, 4), read_basis=torch.ones(2, 2, 5))
    compiled = torch.compile(project, backend="eager", fullgraph=True)
    ids = torch.tensor([0, 1, 99], dtype=torch.int32)
    result = compiled(torch.ones(3, 4), torch.ones(3, 5), ids, torch.ones(3))
    torch.testing.assert_close(result, torch.tensor([[-4., -4., 1., 1.], [1., 1., -4., -4.], [1., 1., 1., 1.]]))
    bank.load_profile(1, torch.eye(4)[:1], read_basis=torch.full((1, 5), 3.), strengths=0.5)
    bank.clear_profile(0)
    result = compiled(torch.ones(3, 4), torch.ones(3, 5), ids, torch.ones(3))
    expected = torch.ones(3, 4)
    expected[1, 0] = -6.5
    torch.testing.assert_close(result, expected)


def _compile_sm120(kernel, signature, constants):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    assert triton.compile(source, target=GPUTarget("cuda", 120, 32)).asm["ptx"]


@pytest.mark.parametrize("strength_is_tensor", [False, True])
def test_symmetric_rank_three_offline(strength_is_tensor):
    _compile_sm120(st._project_subspace_steering_kernel, {
        "InPtr": "*fp32", "OutPtr": "*fp32", "BasisPtr": "*fp32", "GainPtr": "*fp32", "ScalePtr": "*fp32",
        "StrengthPtr": "*fp32", "strength": "fp64", "in_row_stride": "i32", "out_row_stride": "i32",
        "basis_row_stride": "i32", "scale_row_stride": "i32",
    }, dict(HIDDEN=1031, RANK=3, HAS_STRENGTH=True, STRENGTH_IS_TENSOR=strength_is_tensor, HAS_GAIN=True, BLOCK_D=1024))


@pytest.mark.parametrize("rank,dtype", [(1, "*bf16"), (2, "*fp16"), (3, "*fp32")])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_asymmetric_kernel_offline(rank, dtype, inplace, vector):
    sig = dict(OutPtr=dtype, BasisPtr="*fp32", ReadPtr="*bf16", ReadBasisPtr="*fp32", GainPtr="*fp32",
               ScalePtr="*fp32", strength="*fp32" if vector else "fp64", in_row_stride="i32", out_row_stride="i32",
               basis_row_stride="i32", read_row_stride="i32", read_basis_row_stride="i32",
               scale_row_stride="i32", strength_stride="i32")
    constants = dict(READ_DIM=513, HIDDEN=1031, RANK=rank, HAS_STRENGTH_VEC=vector, HAS_GAIN=True,
                     BLOCK_RD=256, BLOCK_D=512)
    if inplace:
        constants["InPtr"] = None
    else:
        sig["InPtr"] = dtype
    _compile_sm120(st._project_asymmetric_subspace_steering_kernel, sig, constants)


@pytest.mark.parametrize("asymmetric,tensor_strength", [(True, False), (True, True), (False, False)])
def test_mutable_strength_bank_kernels_offline(asymmetric, tensor_strength):
    sig = dict(Out="*bf16", Basis="*fp32", Ranks="*i32", Profile="*i32", Scale="*fp32",
               Profile2="*i32", Scale2="*fp32", Gain="*fp32", strength="*fp32", stride="i32")
    constants = dict(P=4, R=3, H=2561, BLOCK_R=4, BLOCK_D=1024)
    if asymmetric:
        sig.update(Read="*bf16", ReadBasis="*fp32", Strengths="*fp32", strength="fp64",
                   strength_stride="i32", read_stride="i32")
        constants.update(READ_DIM=641, BLOCK_RD=512)
        if tensor_strength:
            sig["StrengthTensor"] = "*fp32"
        else:
            constants["StrengthTensor"] = None
        _compile_sm120(st._project_basis_bank_asymmetric_kernel, sig, constants)
    else:
        _compile_sm120(st._project_basis_bank_kernel, sig, constants)


@pytest.mark.parametrize("secondary,gain", [(False, False), (True, False), (True, True)])
def test_bank_kernel_offline_compilation(secondary, gain):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {"Out": "*bf16", "Basis": "*fp32", "Ranks": "*i32", "Profile": "*i32", "Scale": "*fp32"}
    constants = dict(P=64, R=3, H=2560, BLOCK_R=4, BLOCK_D=1024)
    if secondary:
        sig.update(Profile2="*i32", Scale2="*fp32")
    else:
        constants.update(Profile2=None, Scale2=None)
    if gain:
        sig["Gain"] = "*fp32"
    else:
        constants["Gain"] = None
    sig.update(strength="fp64", stride="i32")
    src = ASTSource(fn=st._project_basis_bank_kernel, signature=sig, constexprs=constants)
    assert triton.compile(src, target=GPUTarget("cuda", 120, 32)).asm["ptx"]


def test_single_inplace_kernel_offline_compilation():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(fn=st._project_subspace_steering_kernel, signature={
        "OutPtr": "*bf16", "BasisPtr": "*fp32", "GainPtr": "*fp32", "ScalePtr": "*fp32",
        "StrengthPtr": "*fp32", "strength": "fp64", "in_row_stride": "i32", "out_row_stride": "i32",
        "basis_row_stride": "i32", "scale_row_stride": "i32",
    }, constexprs=dict(InPtr=None, HIDDEN=5120, RANK=1, HAS_STRENGTH=True, STRENGTH_IS_TENSOR=False, HAS_GAIN=True, BLOCK_D=1024))
    assert triton.compile(src, target=GPUTarget("cuda", 120, 32)).asm["ptx"]


def test_nonfinite_selectors_and_scales_are_disabled_without_ub():
    selectors = torch.tensor([0.0, float("nan"), float("inf"), float("-inf"), 1e20, 0.0, 0.0], dtype=torch.float32)
    scales = torch.tensor([0.5, 1.0, 1.0, 1.0, 1.0, float("nan"), float("inf")], dtype=torch.float32)
    rows = torch.arange(len(selectors), dtype=torch.int32)
    ids, gathered = st.gather_token_selection(selectors, scales, rows, 4)
    assert ids.tolist() == [0, -1, -1, -1, -1, -1, -1]
    assert gathered.tolist() == [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_basis_bank_load_respects_post_o_proj_read_site_and_guards_pre_allreduce(tmp_path):
    basis = torch.eye(8)[:2].unsqueeze(0)
    read = torch.arange(16, dtype=torch.float32).view(1, 2, 8)
    path = tmp_path / "post_bank.safetensors"
    save_file(
        {"basis": basis, "read_basis": read},
        path,
        metadata={"schema_version": "2", "format": "flare-runtime-steering-v2", "read_site": "post_o_proj"},
    )
    shard = TensorParallelShard(rank=1, world_size=4)
    bank = st.BasisBank.load(path, CPU, shard=shard)
    assert bank.read_site == "post_o_proj" and not bank.is_pre_o_proj
    assert bank.read_basis.shape == (1, 2, 8)
    torch.testing.assert_close(bank.read_basis, read)
    layer = glm.LayerSteering(1.0, bank, read_basis=read[0], read_site="pre_o_proj")
    assert not layer.is_pre_o_proj
    output = torch.ones(2, 8)
    assert glm.steer_attention(output, layer, _tokens([0, 0], [0.5, 0.5])) is output
    expected = torch.ones(2, 8)
    expected[:, :2] = torch.tensor([-13., -45.])
    torch.testing.assert_close(output, expected)
    with pytest.raises(ValueError, match="reduced output"):
        st.steer_pre_allreduce_partial(torch.ones(2, 8), torch.ones(2, 8), bank, _tokens([0, 0], [1.0, 1.0]))

    bad_meta = tmp_path / "bad_meta.safetensors"
    save_file({"layers.0.basis": basis[0], "layers.0.strength": torch.tensor(0.5)}, bad_meta,
              metadata={"schema_version": "3"})
    with pytest.raises(ValueError, match="schema_version"):
        st.SteeringSidecarV2.load(bad_meta, CPU, hidden_size=8)
    bad_fmt = tmp_path / "bad_fmt.safetensors"
    save_file({"layers.0.basis": basis[0], "layers.0.strength": torch.tensor(0.5)}, bad_fmt,
              metadata={"schema_version": "1", "format": "flare-runtime-steering-v2"})
    with pytest.raises(ValueError, match="schema_version '2'"):
        st.SteeringSidecarV2.load(bad_fmt, CPU, hidden_size=8)
    assert st.validate_sidecar_metadata(None) == {}


def test_inplace_steering_rejects_aliased_operands():
    basis = torch.eye(4)[:2].clone()
    scales = torch.ones(2, 1, dtype=torch.float32)
    gain = torch.zeros(4, dtype=torch.float32)
    svec = torch.ones(2, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        st.project_subspace_steering(basis, basis, 1.0, scales, inplace=True)
    with pytest.raises(ValueError, match="overlap"):
        st.project_subspace_steering(gain.view(1, 4), basis, 1.0, scales[:1], gain_delta=gain, inplace=True)
    with pytest.raises(ValueError, match="overlap"):
        st.project_subspace_steering(svec.view(1, 2), torch.eye(2), svec, scales[:1], inplace=True)
    bank = st.BasisBank(torch.eye(4)[None, :2])
    tokens = _tokens([0, 0], [1.0, 1.0])
    with pytest.raises(ValueError, match="overlap"):
        bank.project(bank.basis[0], tokens, inplace=True)
    with pytest.raises(ValueError, match="overlap"):
        bank.project(gain.view(1, 4), _tokens([0], [1.0]), gain_delta=gain, inplace=True)


def test_single_layer_v1_bank_keeps_profile_strengths_mutable(tmp_path):
    basis = torch.eye(4)[:2]
    path = tmp_path / "v1_layer.safetensors"
    save_file({"layers.0.basis": basis, "layers.0.strength": torch.tensor(0.5)}, path)
    bank = st.BasisBank.load(path, CPU, layer=0)
    assert torch.equal(bank.profile_strengths, torch.full((1, 2), 0.5))
    tokens = _tokens([0], [1.0])
    expected = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
    torch.testing.assert_close(bank.project(torch.ones(1, 4), tokens), expected)
    torch.testing.assert_close(bank.project(torch.ones(1, 4), tokens, strength=1.0), expected)

    ptr = bank.profile_strengths.data_ptr()
    bank.load_profile(0, basis, strengths=0.25)
    assert bank.profile_strengths.data_ptr() == ptr
    assert torch.equal(bank.profile_strengths, torch.tensor([[0.25, 0.25]]))
    torch.testing.assert_close(bank.project(torch.ones(1, 4), tokens), torch.tensor([[0.75, 0.75, 1.0, 1.0]]))

    bank.load_profile(0, basis, strengths=torch.tensor([0.2, 0.8]))
    assert bank.profile_strengths.data_ptr() == ptr
    torch.testing.assert_close(
        bank.project(torch.ones(1, 4), tokens, strength=0.5),
        torch.tensor([[0.9, 0.6, 1.0, 1.0]]),
    )
