# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.3 per-request attention steering and projection ownership."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components import linear
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import STEERING_BUFFER, STEERING_PARAMETER, SteeringSidecarV2
from hyperflare_recipes.recipes.glm53 import contract as glm_contract
from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
from hyperflare_recipes.recipes.glm53 import stack as glm_stack
from hyperflare_recipes.recipes.glm53.batch import BatchInputs, PreparedBatch
from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA
from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA
from hyperflare_recipes.recipes.glm53.speculative import PreparedRound
from hyperflare_recipes.recipes.glm53.steering import (
    MAX_SUBSPACE_RANK,
    LayerSteering,
    SteeringSidecar,
    project_attention_output,
    steer_attention,
)
from ignition.components.sampling import DeviceRequestState
from ignition.components.state import StateLayout
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views


def _orthonormal_basis(rank: int, hidden_size: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _write_sidecar(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


def test_glm53_recipe_imports_without_torch_or_safetensors() -> None:
    script = (
        "import sys\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters\n"
        "assert RECIPE.name == 'glm53'\n"
        "assert isinstance(RECIPE.parameters, Glm53Parameters)\n"
        "assert RECIPE.parameters.steering_sidecar is None\n"
        "forbidden = {'torch', 'triton', 'safetensors'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in glm53/recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_cli_help_exposes_steering_sidecar_without_torch() -> None:
    script = (
        "import contextlib, io, sys\n"
        "from ignition.cli import main\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    for alias in ('glm-5.3-flash', 'glm-5.3-flash-nvfp4'):\n"
        "        try:\n"
        "            main(['export', alias, '--help'], recipes=(RECIPE,))\n"
        "        except SystemExit as err:\n"
        "            assert err.code == 0\n"
        "assert '--steering-sidecar' in buf.getvalue()\n"
        "forbidden = {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml', 'safetensors', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports during glm53 --help: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_parameters_validate_steering_sidecar(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters

    ckpt = RECIPE.checkpoints[0]
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)

    # Default unsteered validates cleanly.
    Glm53Parameters().validate(ctx)

    # Existing sidecar file validates cleanly.
    sidecar_file = tmp_path / "glm53-duo.safetensors"
    sidecar_file.write_bytes(b"placeholder")
    params = Glm53Parameters(steering_sidecar=str(sidecar_file))
    params.validate(ctx)

    # Missing path fails closed with UsageError.
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        Glm53Parameters(steering_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)

    # Blank string fails fast in __post_init__.
    with pytest.raises(ValueError, match="non-empty path string"):
        Glm53Parameters(steering_sidecar="   ")


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("basis_dtype", [torch.float32, torch.bfloat16])
def test_glm53_steering_sidecar_load_and_projection(
    tmp_path: Path,
    rank: int,
    basis_dtype: torch.dtype,
) -> None:
    hidden = 64
    basis = _orthonormal_basis(rank, hidden, seed=10 + rank).to(basis_dtype)
    sidecar_path = _write_sidecar(
        tmp_path / f"rank{rank}_{basis_dtype}.safetensors",
        {
            "layers.5.strength": torch.tensor(1.0, dtype=torch.float32),
            "layers.5.basis": basis,
            "layers.12.strength": torch.tensor(0.5, dtype=torch.float32),
            "layers.12.basis": _orthonormal_basis(rank, hidden, seed=99 + rank).to(basis_dtype),
        },
    )
    loaded = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=45)
    assert sorted(loaded.layers) == [5, 12]
    assert loaded.sha256 == hashlib.sha256(sidecar_path.read_bytes()).digest()
    assert loaded.layers[5].basis.dtype == torch.float32
    assert loaded.layers[5].basis.shape == (rank, hidden)

    # Verify declare_weights discovers SteeringSidecar basis tensors under the steering component.
    @dataclass(frozen=True)
    class _StubWeights:
        steering: SteeringSidecar
    decl = declare_weights(_StubWeights(steering=loaded), components={"steering": "steering"})
    views = list(declared_views(decl))
    assert len(views) == 2
    assert all(v[0].startswith("weights.steering.layers[") and v[0].endswith("].basis") for v in views)

    # Verify alpha=0 is bitwise pristine and alpha=1 erases the rank-K subspace.
    torch.manual_seed(7)
    x = torch.randn((4, hidden), dtype=torch.bfloat16)
    zero_scales = torch.zeros((4, 1), dtype=torch.float32)
    out_zero = steer_attention(x, loaded.layers[5], zero_scales)
    assert torch.equal(out_zero, x)

    mixed_scales = torch.tensor([[0.0], [0.5], [1.0], [1.0]], dtype=torch.float32)
    out_mixed = steer_attention(x, loaded.layers[5], mixed_scales)
    assert torch.equal(out_mixed[0], x[0])

    b_f32 = loaded.layers[5].basis
    # Full removal (scale=1, strength=1) zeroes projection onto the orthonormal basis.
    proj_full = (out_mixed[2:].float() @ b_f32.T).abs().max().item()
    assert proj_full < 5e-2 if basis_dtype == torch.bfloat16 else proj_full < 1e-2

    # Half removal (scale=0.5, strength=1) halves the projection component.
    orig_proj = x[1:2].float() @ b_f32.T
    half_proj = out_mixed[1:2].float() @ b_f32.T
    torch.testing.assert_close(half_proj, 0.5 * orig_proj, atol=2e-2, rtol=5e-2)


def test_glm53_steering_sidecar_validation_rejects_malformed(tmp_path: Path) -> None:
    hidden = 32
    valid_b = _orthonormal_basis(2, hidden, seed=1)

    # Out-of-range layer index.
    p = _write_sidecar(
        tmp_path / "oob.safetensors",
        {"layers.45.strength": torch.tensor(1.0), "layers.45.basis": valid_b},
    )
    with pytest.raises(ValueError, match="outside the GLM-5.3 decoder"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    assert MAX_SUBSPACE_RANK == 3
    p = _write_sidecar(
        tmp_path / "big_rank.safetensors",
        {
            "layers.0.strength": torch.tensor(1.0),
            "layers.0.basis": _orthonormal_basis(MAX_SUBSPACE_RANK + 1, hidden, seed=2),
        },
    )
    with pytest.raises(ValueError, match="1 <= rank <= 3"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-orthogonal rows.
    non_orth = torch.stack([valid_b[0], valid_b[0]], dim=0)
    p = _write_sidecar(
        tmp_path / "non_orth.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": non_orth},
    )
    with pytest.raises(ValueError, match="must be orthogonal"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-unit-norm row.
    bad_norm = valid_b.clone()
    bad_norm[0] *= 2.0
    p = _write_sidecar(
        tmp_path / "bad_norm.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": bad_norm},
    )
    with pytest.raises(ValueError, match="zero or unit-norm"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Negative strength.
    p = _write_sidecar(
        tmp_path / "neg.safetensors",
        {"layers.1.strength": torch.tensor(-0.1), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="negative-strength"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Positive strength with all-zero basis.
    p = _write_sidecar(
        tmp_path / "zero_basis.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": torch.zeros((2, hidden))},
    )
    with pytest.raises(ValueError, match="all-zero basis"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Zero effective layers.
    p = _write_sidecar(
        tmp_path / "zero_strength.safetensors",
        {"layers.1.strength": torch.tensor(0.0), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="at least one positive-strength layer"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)


@pytest.mark.parametrize("layer_count", [None, 45])
def test_glm53_hybrid_sidecar_preserves_folded_directions_and_declares_weights(tmp_path, layer_count):
    path = tmp_path / "hybrid.safetensors"
    tensors = {}
    for index, rank, width in ((0, 3, 8192), (3, 2, 16384), (7, 1, 16384)):
        prefix = f"layers.{index}."
        tensors[prefix + "basis"] = _orthonormal_basis(rank, 4096, seed=index).bfloat16()
        tensors[prefix + "strength"] = torch.linspace(0.25, 2.0, rank)
        # Deliberately parallel, non-unit read rows retain the folded projection magnitude.
        tensors[prefix + "read_basis"] = torch.linspace(0.5, 1.5, width).repeat(rank, 1).bfloat16()
    save_file(tensors, path, metadata={
        "schema_version": "2", "format": "flare-runtime-steering-v2", "read_site": "pre_o_proj",
        "strength_semantics": "per_direction_vector", "read_basis_norm_convention": "unnormalized_folded_wo_t",
    })
    sidecar = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=4096, layer_count=layer_count)
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    assert set(sidecar.layers) == {0, 3, 7}
    for omitted in (1, 44, 45):
        assert sidecar.layers.get(omitted) is None
    declaration = declare_weights({"steering": sidecar}, components={"steering": "steering"})
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    assert len(views) == len(tensors)
    for index, layer in sidecar.layers.items():
        assert layer.is_pre_o_proj
        for field in ("basis", "read_basis", "strength"):
            tensor = views[f"steering.layers[{index}].{field}"]
            assert tensor is getattr(layer, field) and tensor.is_contiguous()
            torch.testing.assert_close(tensor, tensors[f"layers.{index}.{field}"].float(), atol=0, rtol=0)


def test_glm53_post_projection_oblique_uses_reduced_rows_and_keeps_disabled_bits(tmp_path):
    path = tmp_path / "oblique.safetensors"
    basis = torch.eye(2, 4096)
    read = torch.zeros_like(basis)
    read[:, 1:4] = torch.tensor([[2., 3., 1.], [4., 1., 2.]])
    strength = torch.tensor([0.25, 1.5])
    save_file({"layers.3.basis": basis, "layers.3.strength": strength, "layers.3.read_basis": read},
              path, metadata={"format": "flare-runtime-steering-v2", "schema_version": "2",
                              "read_site": "post_o_proj", "read_basis_norm_convention": "unnormalized_oblique_proj"})
    shard = TensorParallelShard(3, 4)
    cpu = torch.device("cpu")
    shared = SteeringSidecarV2.load(path, cpu, hidden_size=4096, shard=shard).layers[3]
    layer = SteeringSidecar.load(path, cpu, hidden_size=4096).layers[3]
    assert not shared.is_pre_o_proj and not layer.is_pre_o_proj
    assert layer.projection_hook(shard, row_shard=False, expected_width=4096) is None
    torch.testing.assert_close(shared.read_basis, read, atol=0, rtol=0)
    decoder = object.__new__(glm_decoder.PreparedGlmLayer)
    decoder.steering = layer
    x = torch.arange(4 * 4096, dtype=torch.float32).reshape(4, 4096) / 1024
    x[0, 1] = -0.0
    x[1, 2].view(torch.int32).fill_(0x7FC01234)
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]])
    expected = x.clone()
    expected[2:] -= ((x[2:] @ read.T) * scales[2:] * strength) @ basis
    result = decoder._apply_attention_steering(x, scales)
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
    assert result is not x


def test_glm53_kda_mxfp8_prefill_materializes_gated_rows_only_for_input_steering(monkeypatch):
    from b12x.quantization import mxfp8
    from hyperflare_recipes.recipes.glm53.weight_gather import _mxfp8_from_parts

    # Build the same MXFP8 views on CPU without the device-only address checks.
    def cpu_rows(values, compact, physical):
        rows, width = values.shape
        return _mxfp8_from_parts(values, physical, in_features=width, padded_in_features=width,
                                 out_features=rows, scale_rows=compact.view(torch.float8_e8m0fnu)).weight

    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", cpu_rows)
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda x: x.permute(5, 2, 4, 0, 1, 3).view(torch.uint8))
    requests, finalizers = [], []
    monkeypatch.setattr(linear, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(linear, "register_finalizer", lambda session, fn, **kw: finalizers.append(fn))
    cpu = torch.device("cpu")
    scratch = KDAScratch.allocate(128, 16, cpu)
    width = scratch.gated.shape[1]
    values, compact, physical = mxfp8.dense_rows_storage_shapes(4096, width)
    w = torch.zeros(values, dtype=torch.float8_e4m3fn)
    w[:, 0].copy_(torch.ones(4096))
    weight = _mxfp8_from_parts(w, torch.full(physical, 127, dtype=torch.uint8), in_features=width,
                                padded_in_features=width, out_features=4096,
                                scale_rows=torch.full(compact, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu))
    op = object.__new__(PreparedGlmKDA)
    op.device, op.mode, op.row_shard, op.projections = cpu, "prefill", False, {}
    shard = TensorParallelShard(2, 4)
    basis = torch.eye(1, 4096)

    def prepare(steering):
        return op._prepare_output_projection(weight, scratch, steering, shard, session=None, name="kda.o_proj",
                                             workspace=torch.empty(0, dtype=torch.uint8))

    for steering in (None, LayerSteering(1., basis), LayerSteering(1., basis, 2 * basis)):
        encoded = prepare(steering)
        assert encoded is not None and op.projections["o_proj"].encoded.values.shape == (128, width)
    read = torch.zeros(1, 8192)
    read[0, 2 * width + 1] = 3.
    assert prepare(LayerSteering(torch.tensor([0.5]), basis, read, "pre_o_proj")) is None
    proj = op.projections["o_proj"]
    assert proj.encoded is None and proj.steering_hook is op._pre_o_proj_steering

    # Unit scales make the E4M3 payload the exact weight matrix.
    def cpu_mm(source, packed, *, out, **kwargs):
        return torch.mm(source, packed.weight.values.bfloat16().T, out=out)

    monkeypatch.setattr(linear.blockscaled, "mm", cpu_mm)
    scratch.gated[:, :2] = torch.tensor([1., 2.])
    scales = torch.ones(128, 1)
    scales[::2] = -0.
    result = project_attention_output(proj, scratch.gated, op._pre_o_proj_steering, scales)
    assert torch.equal(result[:, 0].float(), 1 - scales[:, 0] * 3)
    assert result[:, 1:].eq(1).all()
    assert proj.steering_hook.token_scale is None
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        project_attention_output(proj, scratch.gated, op._pre_o_proj_steering, None)


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("step", [2, 4])
def test_glm53_mla_slices_scale_with_expanded_rows(monkeypatch, selected, step):
    requests = []
    monkeypatch.setattr(linear, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(linear.bf16_gemv, "mm", lambda x, w, *, out, **kw: torch.mm(x, w.T, out=out))
    op = object.__new__(PreparedGlmMLA)
    op.row_shard_slice = step
    # Isolate the output projection from sparse attention and absorption kernels.
    op.attention = lambda absorbed, *args, **kw: absorbed
    op.value_expansion = lambda x, weight=None: x
    op._prepare_query_slice = lambda x, weights=None: x
    layer = LayerSteering(torch.tensor([0.5]), torch.eye(1, 4096), torch.full((1, 64), 0.25), "pre_o_proj")
    hook = layer.projection_hook(None, row_shard=True, expected_width=64)
    op._pre_o_proj_steering = hook
    h = torch.arange(1, 5, dtype=torch.bfloat16)[:, None, None].expand(4, 2, 32).contiguous()
    w = torch.eye(4096, 64, dtype=torch.bfloat16)
    proj = linear.prepare_projection(h[:step].flatten(1), w, h.new_empty((step, 4096)),
                                     session=None, name="mla.o_proj", workspace=None, steering_hook=hook)
    op.projections = {"o_proj": proj.functional(session=None)}
    attend = op.attend_selected_shard if selected else op.attend_prepared_shard
    pos = torch.arange(4)
    slab = torch.empty(64, 528, dtype=torch.uint8)

    def run(x, scale):
        return attend(x, pos, pos, pos, slab, token_scale=scale)

    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        run(h, None)
    scale = torch.tensor([[0.], [0.25], [-0.], [1.]])
    if step == 2 and not selected:
        with torch._subclasses.fake_tensor.FakeTensorMode(allow_non_fake_inputs=True) as mode:
            assert run(mode.from_tensor(h), mode.from_tensor(scale)).shape == (4, 4096)
        run = torch.compile(run, backend="eager", fullgraph=True)
    for scales in (scale, scale.flip(0)):
        expected = h.flatten(1) @ w.T
        expected[:, 0] -= (h[:, 0, 0] * scales[:, 0] * 8).bfloat16()
        assert torch.equal(run(h, scales), expected)
        assert hook.token_scale is None


def test_glm53_block_fp8_reads_bf16_before_reduction(monkeypatch):
    from hyperflare_recipes.components import block_fp8

    requests, finalizers = [], []
    monkeypatch.setattr(block_fp8, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(block_fp8, "register_finalizer", lambda session, fn: finalizers.append(fn))
    monkeypatch.setattr(block_fp8, "_project", lambda x, values, *args, **kw: x @ values.bfloat16().T)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    weight = block_fp8.BlockFP8Weight(torch.eye(128).to(torch.float8_e4m3fn), torch.ones(1, 1))
    op = object.__new__(PreparedGlmKDA)
    op.mode, op.row_shard, op.projections = "prefill", False, {}
    steering = LayerSteering(1., torch.eye(1, 128), torch.full((1, 128), 0.25), "pre_o_proj")
    scratch = SimpleNamespace(gated=x, output=torch.empty_like(x))
    op._prepare_output_projection(weight, scratch, steering, None, session=None, name="o_proj", workspace=None)
    projection = op.projections["o_proj"]
    projection.workspace_nbytes = 0
    scales = torch.tensor([[0.5], [-0.]])
    result = project_attention_output(projection, x, op._pre_o_proj_steering, scales, weight=weight)
    expected = x.clone()
    expected[0, 0] = -15
    assert torch.equal(result, expected)


def test_glm53_batch_inputs_speculative_metadata_and_contract_bindings() -> None:
    dev = torch.device("cpu")

    # Unsteered omits steering_scales buffer and core_parameters.
    plain_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=False)
    assert plain_inputs.steering_scales is None
    assert STEERING_BUFFER not in plain_inputs.buffers()

    # Steered exposes steering_scales buffer.
    steered_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=True)
    assert steered_inputs.steering_scales is not None
    assert steered_inputs.steering_scales.shape == (4,)
    assert steered_inputs.steering_scales.dtype == torch.float32
    assert STEERING_BUFFER in steered_inputs.buffers()

    # PreparedBatch.begin gathers per-token steering_scale with 0.0 on padded tail tokens.
    requests = DeviceRequestState.allocate(dev, vocab_size=154880, capacity=4)
    requests.generation[0] = 1
    requests.generation[1] = 1
    requests.consumed_tokens[0] = 0
    requests.consumed_tokens[1] = 0
    steered_inputs.live_rows.fill_(1)
    steered_inputs.row_slot_ids[0] = 0
    steered_inputs.row_generations[0] = 1
    steered_inputs.query_lengths[0] = 5
    steered_inputs.steering_scales.copy_(torch.tensor([0.75, 0.25, 0.5, 1.0]))
    steered_inputs.page_tables[0, 0] = 0

    batch = object.__new__(PreparedBatch)
    batch.inputs = steered_inputs
    batch.requests = requests
    batch.capacity = requests.capacity
    batch.rows = 1
    batch.tokens = 8
    batch.blocks = 4
    batch.mode = "prefill"
    batch.shard = TensorParallelShard(0, 1)
    batch.sample_count = 1
    batch.verification_columns = 1
    batch._has_steering = True
    batch.shards = SimpleNamespace(token_slots=lambda pos, _pages: pos)
    batch.token_state = SimpleNamespace(
        gather=lambda: (
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
        )
    )
    val_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
    val_sum[0, 4] = 1
    present = torch.tensor([True, False, False, False])
    out_meta = batch.begin(val_sum, present)

    # Unsteered PreparedBatch (_has_steering=False, e.g. PreparedRound.validator) skips steering gather.
    batch._has_steering = False
    unsteered_meta = batch.begin(val_sum, present)
    assert unsteered_meta.steering_scale is None

    # Steered PreparedBatch paired with unsteered BatchInputs fails closed.
    batch._has_steering = True
    batch.inputs = plain_inputs
    with pytest.raises(ValueError, match="requires submission-row steering scales"):
        batch.begin(val_sum, present)
    batch.inputs = steered_inputs
    assert out_meta.steering_scale is not None
    assert out_meta.steering_scale.shape == (8, 1)
    assert out_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75] * 5 + [0.0] * 3)

    # PreparedRound.target_metadata gathers per-token steering scales for speculative [B * W] tokens.
    round_stub = object.__new__(PreparedRound)
    round_stub.batch = 2
    round_stub.width = 3
    round_stub.owner = SimpleNamespace(
        inputs=steered_inputs,
        requests=requests,
        shards=SimpleNamespace(token_slots=lambda pos, _bt: pos),
    )
    slots = torch.tensor([0, 1], dtype=torch.int64)
    limits = torch.tensor([2, 3], dtype=torch.int32)
    active = torch.tensor([True, True], dtype=torch.bool)
    before = torch.tensor([0, 0], dtype=torch.int32)
    candidates = torch.arange(6, dtype=torch.int64).view(2, 3)
    spec_meta = round_stub.target_metadata(slots, limits, active, before, candidates)
    assert spec_meta.steering_scale is not None
    assert spec_meta.steering_scale.shape == (6, 1)
    assert spec_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75, 0.75, 0.25, 0.25, 0.25, 0.0])

    # Contract preparation binds steering_scale ONLY when steering=True and ONLY on text-forward kinds.
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    pool = SimpleNamespace(layout=layout)
    base_fields = tuple(steered_inputs.buffers())
    sigs = {
        "prefill8": GraphSignature("prefill", 1, 8, base_fields),
        "decode2": GraphSignature("decode", 2, 1, tuple(f for f in base_fields if f not in ("token_ids", "query_lengths"))),
        "spec2x3": GraphSignature("speculative", 2, 3, base_fields),
        "resume2": GraphSignature("resume", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", STEERING_BUFFER)),
        "snapshot2": GraphSignature("snapshot", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")),
    }
    plain_sigs = {
        k: GraphSignature(v.kind, v.batch_capacity, v.token_capacity, tuple(f for f in v.inputs if f != STEERING_BUFFER))
        for k, v in sigs.items()
    }
    plain_contract = glm_contract.prepare(plain_sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=False)
    assert not plain_contract.get("core_parameters")

    steered_contract = glm_contract.prepare(sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=True)
    core_params = steered_contract["core_parameters"]
    assert len(core_params) == 1
    assert core_params[0]["name"] == STEERING_PARAMETER
    assert core_params[0]["default_value"] == 0.0
    assert core_params[0]["range"] == {"min": 0.0, "max": 1.0}
    by_name = {g["graph"]: g for g in steered_contract["graphs"]}
    for gname in ("prefill8", "decode2", "spec2x3", "resume2"):
        assert any(inp["buffer"] == STEERING_BUFFER for inp in by_name[gname]["inputs"])
    assert not any(inp["buffer"] == STEERING_BUFFER for inp in by_name["snapshot2"]["inputs"])


@pytest.mark.parametrize("sharded", [False, True])
def test_glm53_decoder_serial_and_sharded_steering_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    sharded: bool,
) -> None:
    """PreparedDecoder passes full or shard-indexed token_scale to steered layers and fails closed if missing."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=5)
    steering = SteeringSidecar(
        layers={1: LayerSteering(strength=1.0, basis=basis)},
        sha256=b"\x01" * 32,
    )
    recorded: list[tuple[int, list[float]]] = []

    class _StubLayer:
        def __init__(self, idx: int, layer_steering: LayerSteering | None) -> None:
            self.idx = idx
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = False
            self.row_shard_mla = False

        def __call__(self, source, _meta, _carry=None, *, token_scale=None, **_kw):
            if self.steering is not None:
                att = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, source[:, 0, :], token_scale)
                recorded.append((self.idx, token_scale.squeeze(1).tolist()))
                source = att[:, None, :].expand(-1, 4, -1).contiguous()
            return source, None

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = False
    dec.shard_rows = torch.tensor([1, 3, 5], dtype=torch.int64) if sharded else None
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubLayer(0, None), _StubLayer(1, steering.layers[1]), _StubLayer(2, None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    expected = [0.2, 0.6, 1.0] if sharded else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert len(recorded) == 1
    assert recorded[0][0] == 1
    assert recorded[0][1] == pytest.approx(expected)

    # Fail closed if steering_scale is omitted when weights.steering is enabled.
    meta_missing = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        dec(meta_missing)


@pytest.mark.parametrize("mlp_quarters", [False, True])
def test_glm53_decoder_pipelined_passes_exact_shard_scales(
    monkeypatch: pytest.MonkeyPatch,
    mlp_quarters: bool,
) -> None:
    """_call_pipelined indexes scale_a/scale_b with shard_rows_a/shard_rows_b across halves and quarters."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=13)
    steering = SteeringSidecar(
        layers={0: LayerSteering(strength=1.0, basis=basis)},
        sha256=b"\x02" * 32,
    )
    recorded_halves: list[tuple[list[float], list[float]]] = []

    class _StubPipeLayer:
        def __init__(self, layer_steering: LayerSteering | None) -> None:
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = False
            self.row_shard_mla = False

        def forward_pipelined(self, incoming, _meta, *, scale_a=None, scale_b=None, **_kw):
            if self.steering is not None:
                assert scale_a is not None and scale_b is not None
                recorded_halves.append((scale_a.squeeze(1).tolist(), scale_b.squeeze(1).tolist()))
            return incoming, None

    monkeypatch.setattr(glm_stack, "_split_recurrent_metadata", lambda m, _h: (m, m))
    monkeypatch.setattr(glm_stack, "order_barrier", lambda *_a, **_kw: None)

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = True
    dec.mlp_quarters = mlp_quarters
    dec.half_tokens = 4
    dec.shard_rows_a = torch.tensor([0, 2], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([5, 7], dtype=torch.int64)
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubPipeLayer(steering.layers[0]), _StubPipeLayer(None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7], [0.8]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([8], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(8, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    assert len(recorded_halves) == 1
    assert recorded_halves[0][0] == pytest.approx([0.1, 0.3])
    assert recorded_halves[0][1] == pytest.approx([0.6, 0.8])
class _MockAsyncCR:
    """Lightweight async collective double for CPU execution of PreparedGlmLayer pipelined paths."""

    def __init__(self, transform=None) -> None:
        self._transform = transform

    def start(self, x, _channel_token=None, *, dependencies=()):
        del dependencies
        return x if self._transform is None else self._transform(x)

    def finish(self, pending, _dep):
        return pending


def _dispatch_layer(basis, strength, pre):
    if pre:
        return LayerSteering(strength, basis, torch.tensor([[2.], [3.]]), "pre_o_proj")
    return LayerSteering(strength, basis)


def _partial(raw, steering, token_scale):
    if steering is None or not steering.is_pre_o_proj:
        return raw
    hook = steering.projection_hook(None, row_shard=True, expected_width=1)
    return hook(raw[:, :1], raw.clone(), token_scale)


def _expected_attention(raw, steering, token_scale):
    return steer_attention(raw, steering, token_scale, read_input=raw[:, :1] if steering.is_pre_o_proj else None)


@pytest.mark.parametrize("row_mode", ["standard_kda", "standard_mla", "row_shard_kda", "row_shard_mla",
                                     "gathered_kda", "gathered_mla"])
@pytest.mark.parametrize("has_carry", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_prepared_glm_layer_call_executes_real_attention_steering(
    row_mode: str,
    has_carry: bool,
    pre: bool,
) -> None:
    """Directly invoke PreparedGlmLayer.__call__ across KDA/MLA and row-sharded serial paths."""
    hidden = 16
    tokens = 4
    gen = torch.Generator(device="cpu").manual_seed(101)
    basis = _orthonormal_basis(2, hidden, seed=21)
    layer_steering = _dispatch_layer(basis, 0.8, pre)
    raw_att = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16)
    token_scale = torch.tensor([[0.0], [0.5], [1.0], [0.25]], dtype=torch.float32)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.has_carry = has_carry
    layer.row_shard_kda = row_mode == "row_shard_kda"
    layer.row_shard_mla = row_mode == "row_shard_mla"
    layer.module = SimpleNamespace(
        block_type="indexed_attention" if "mla" in row_mode else "linear_attention"
    )
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.attention_gather = None
    layer.attention_reduce = None
    layer.mlp_gather = None
    layer.mlp_reduce = None
    layer.post = None
    layer.mlp = lambda x: x
    layer.sinit_gather = None
    layer.halo_gather = None
    layer.scan_gather = None
    layer.cache_gather = None
    layer._sync_gather = lambda _op, x, _tok, **_kw: x
    layer._sync_reduce = lambda _op, x, _tok, **_kw: x

    if row_mode == "row_shard_kda":
        layer.attention = SimpleNamespace(
            pack_initial_state=lambda _m: torch.zeros(1),
            project_input_shard=lambda x, weights=None: (x, x, x),
            pack_conv_halo=lambda x, _m: x,
            project_forget_shard=lambda x, weights=None: x,
            summarize_segment=lambda *a, **kw: (a[0], a[0]),
            project_gate_shard=lambda x, weights=None: x,
            finalize_segment=lambda *a, **kw: (a[0], a[0], a[0], a[0]),
            output_shard=lambda *a, **kw: _partial(raw_att, layer.steering, kw.get("token_scale")),
            commit_state=lambda *a, **kw: None,
        )
    elif row_mode == "row_shard_mla":
        layer.attention = SimpleNamespace(
            project_shard=lambda x: (x, x, x, x),
            write_and_gather_context=lambda x, _m: (x, x),
            select_shard=lambda *a, metadata=None: (a[0], a[0]),
            attend_selected_shard=lambda *a, **kw: _partial(raw_att, layer.steering, kw.get("token_scale")),
        )
    elif row_mode.startswith("gathered"):
        layer.attention_gather = object()
        layer.scale_gather = object() if pre else None
        peer = torch.tensor([[0.875], [1.], [0.1234567], [0.]])
        full_raw = torch.cat((raw_att.flip(0), raw_att))

        def gather(op, x, channel, **kw):
            if op is layer.scale_gather:
                return torch.cat((peer.view(1, -1).view(torch.bfloat16), x))
            return torch.cat((x, x))

        def attend(x, meta, **kwargs):
            partial = _partial(full_raw, layer.steering, kwargs.get("token_scale"))
            if layer.steering is not None and pre:
                assert torch.equal(partial[:tokens], _expected_attention(full_raw[:tokens], layer.steering, peer))
            return partial

        layer._sync_gather = gather
        layer._sync_reduce = lambda op, x, channel: x[-tokens:]
        layer.attention = attend
    else:
        layer.attention = lambda x, _m, **kw: _partial(raw_att, layer.steering, kw.get("token_scale"))

    src = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    carry = (src, src, src) if has_carry else None
    layer(src, SimpleNamespace(), carry=carry, token_scale=token_scale)

    assert len(seen_mlp_att) == 1
    expected = _expected_attention(raw_att, layer_steering, token_scale)
    assert torch.equal(seen_mlp_att[0].view(torch.uint16), expected.view(torch.uint16))
    # Row 0 (scale=0.0) must remain bitwise identical to raw_att.
    assert torch.equal(seen_mlp_att[0][0].view(torch.uint16), raw_att[0].view(torch.uint16))

    # Fail closed if token_scale is None while steering is enabled.
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        layer(src, SimpleNamespace(), carry=carry, token_scale=None)

    # Unsteered layer passes raw_att untouched even when token_scale is None.
    seen_mlp_att.clear()
    layer.steering = None
    layer.scale_gather = None
    layer(src, SimpleNamespace(), carry=carry, token_scale=None)
    assert torch.equal(seen_mlp_att[0].view(torch.uint16), raw_att.view(torch.uint16))


@pytest.mark.parametrize("block_type", ["linear_attention", "indexed_attention"])
@pytest.mark.parametrize("contiguous_shards", [False, True])
@pytest.mark.parametrize("has_carry", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_prepared_glm_layer_forward_pipelined_executes_real_steering(
    block_type: str,
    pre: bool,
    contiguous_shards: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer.forward_pipelined across KDA/MLA, contiguous_shards, and has_carry."""
    hidden = 16
    world = 2
    shard_tokens = 2
    half_tokens = world * shard_tokens  # 4
    rank = 1
    gen = torch.Generator(device="cpu").manual_seed(202)
    basis = _orthonormal_basis(2, hidden, seed=22)
    layer_steering = _dispatch_layer(basis, 0.9, pre)

    full_raw = torch.randn((half_tokens * 2, hidden), generator=gen, dtype=torch.bfloat16)
    if contiguous_shards:
        base = rank * (shard_tokens * 2)
        rows_a = torch.arange(base, base + shard_tokens)
        rows_b = torch.arange(base + shard_tokens, base + shard_tokens * 2)
    else:
        rows_a = torch.arange(rank * shard_tokens, (rank + 1) * shard_tokens)
        rows_b = torch.arange(half_tokens + rank * shard_tokens, half_tokens + (rank + 1) * shard_tokens)

    full_scales = torch.tensor([[0.0], [0.15], [0.3], [0.45], [0.6], [0.75], [0.9], [1.0]], dtype=torch.float32)
    scale_a = full_scales.index_select(0, rows_a)
    scale_b = full_scales.index_select(0, rows_b)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    def _rs_slice(x: torch.Tensor) -> torch.Tensor:
        return x[rank * shard_tokens : (rank + 1) * shard_tokens].contiguous()

    def _ag_expand(x: torch.Tensor) -> torch.Tensor:
        return x.repeat(world, 1)

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = False
    layer.row_shard_mla = False
    layer.has_carry = has_carry
    layer.contiguous_shards = contiguous_shards
    layer.shard_tokens = shard_tokens
    layer.half_tokens = half_tokens
    layer.module = SimpleNamespace(block_type=block_type)
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_attention_gather_a = _MockAsyncCR(_ag_expand)
    layer.cr_attention_gather_b = _MockAsyncCR(_ag_expand)
    layer.attention_gather_b = object()
    layer.scale_gather = object() if pre else None

    def _gather(op, x, _tok, **_kw):
        if op is not layer.scale_gather:
            return _ag_expand(x)
        peer = full_scales[:half_tokens] if contiguous_shards else torch.cat((
            full_scales[:shard_tokens], full_scales[half_tokens:half_tokens + shard_tokens]))
        return torch.cat((peer.view(1, -1).view(torch.bfloat16), x))

    layer._sync_gather = _gather
    layer.cr_attention_reduce_a = _MockAsyncCR(_rs_slice)
    layer.cr_attention_reduce_b = _MockAsyncCR(_rs_slice)
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)

    if block_type == "linear_attention":
        half_a_out = torch.zeros((half_tokens, hidden), dtype=torch.bfloat16)
        half_b_out = torch.zeros((half_tokens, hidden), dtype=torch.bfloat16)
        half_a_out[rank * shard_tokens : (rank + 1) * shard_tokens] = full_raw.index_select(0, rows_a)
        half_b_out[rank * shard_tokens : (rank + 1) * shard_tokens] = full_raw.index_select(0, rows_b)
        calls = iter([half_a_out, half_b_out])
        layer.attention = lambda _norm, _meta, records=None, token_scale=None: _partial(
            next(calls), layer_steering, token_scale)
    else:
        layer.attention = lambda _full_norm, _meta, token_scale=None: _partial(full_raw, layer_steering, token_scale)

    a_t = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
    b_t = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
    if has_carry:
        incoming = (a_t, a_t, a_t, a_t, b_t, b_t, b_t)
        pending = (_MockAsyncCR(), b_t)
    else:
        incoming = (a_t, b_t)
        pending = None

    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        meta_a=SimpleNamespace(),
        meta_b=SimpleNamespace(),
        pending_mlp_b=pending,
        scale_a=scale_a,
        scale_b=scale_b,
    )

    assert len(seen_mlp_att) == 2
    exp_a = _expected_attention(full_raw.index_select(0, rows_a), layer_steering, scale_a)
    exp_b = _expected_attention(full_raw.index_select(0, rows_b), layer_steering, scale_b)
    assert torch.equal(seen_mlp_att[0].view(torch.uint16), exp_a.view(torch.uint16))
    assert torch.equal(seen_mlp_att[1].view(torch.uint16), exp_b.view(torch.uint16))


@pytest.mark.parametrize("mlp_quarters", [False, True])
@pytest.mark.parametrize("has_carry", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_prepared_glm_layer_row_shard_kda_pipelined_executes_real_steering(
    monkeypatch: pytest.MonkeyPatch,
    pre: bool,
    mlp_quarters: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer._forward_pipelined_row_shard_kda across half and 4-quarter MLP."""
    hidden = 16
    shard_tokens = 4
    q = shard_tokens // 2
    gen = torch.Generator(device="cpu").manual_seed(303)
    basis = _orthonormal_basis(2, hidden, seed=23)
    layer_steering = _dispatch_layer(basis, 1.0, pre)

    raw_a = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    raw_b = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    scale_a = torch.tensor([[0.0], [0.25], [0.5], [0.75]], dtype=torch.float32)
    scale_b = torch.tensor([[1.0], [0.0], [0.4], [0.8]], dtype=torch.float32)

    monkeypatch.setattr(glm_decoder, "order_barrier", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "dma_gather_enqueue", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "stream_event_wait", lambda *_a, **_kw: None)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = True
    layer.row_shard_mla = False
    layer.mlp_quarters = mlp_quarters
    layer.has_carry = has_carry
    layer.shard_tokens = shard_tokens
    layer.q_shard_tokens = q
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_sinit_gather = _MockAsyncCR()
    layer.cr_halo_gather = _MockAsyncCR()
    layer.cr_scan_gather = _MockAsyncCR()
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer.stream_handle = 0
    layer._ev_handoff = SimpleNamespace(handle=0)
    layer._ev_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer.mlp_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer._op_layout = lambda _op: ((q, hidden), (hidden, 1), torch.bfloat16)
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)
    layer._finish_pipelined_ffn_quarters = lambda ffns, ffn_shs, carries, **_kw: (ffns, None, None)

    raw_chunks = (
        [*raw_a.split(q, dim=0), *raw_b.split(q, dim=0)]
        if mlp_quarters
        else [raw_a, raw_b]
    )
    chunk_iter = iter(raw_chunks)
    layer.attention = SimpleNamespace(
        zero_copy_segment=False,
        segment_projected_width=hidden,
        segment_raw_g_width=hidden,
        pack_initial_state=lambda _m: torch.zeros(1),
        project_input_shard=lambda x, out=None, weights=None: (x, x, x),
        project_forget_shard=lambda x, out=None, weights=None: x,
        pack_conv_halo=lambda x, _m: x,
        summarize_segment=lambda *a, **kw: (a[0], a[0]),
        project_gate_shard=lambda x, weights=None: x,
        finalize_segment=lambda *a, **kw: (
            torch.zeros((shard_tokens, hidden)),
            torch.zeros((shard_tokens, hidden)),
            torch.tensor([shard_tokens], dtype=torch.int32),
            torch.tensor([shard_tokens], dtype=torch.int32),
            torch.zeros(1),
            torch.zeros(1),
        ),
        output_shard=lambda *a, **kw: _partial(next(chunk_iter), layer_steering, kw.get("token_scale")),
        commit_state=lambda *a, **kw: None,
    )

    if mlp_quarters:
        qt = torch.zeros((q, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            c = (qt, qt, qt)
            incoming = (qt, qt, qt, c, c, c, c)
            pending = (SimpleNamespace(handle=0), qt, qt)
        else:
            incoming = (qt, qt, qt, qt)
            pending = None
    else:
        ht = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            incoming = (ht, ht, ht, ht, ht, ht, ht)
            pending = (_MockAsyncCR(), ht)
        else:
            incoming = (ht, ht)
            pending = None

    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        pending_mlp_b=pending,
        scale_a=scale_a,
        scale_b=scale_b,
    )

    expected_scales = (
        [*scale_a.split(q, dim=0), *scale_b.split(q, dim=0)]
        if mlp_quarters
        else [scale_a, scale_b]
    )
    assert len(seen_mlp_att) == len(raw_chunks)
    for got, raw, sc in zip(seen_mlp_att, raw_chunks, expected_scales):
        exp = _expected_attention(raw, layer_steering, sc)
        assert torch.equal(got.view(torch.uint16), exp.view(torch.uint16))


@pytest.mark.parametrize("mlp_quarters", [False, True])
@pytest.mark.parametrize("has_carry", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_prepared_glm_layer_row_shard_mla_pipelined_executes_real_steering(
    monkeypatch: pytest.MonkeyPatch,
    pre: bool,
    mlp_quarters: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer._forward_pipelined_row_shard_mla across half and 4-quarter MLP."""
    hidden = 16
    shard_tokens = 4
    q = shard_tokens // 2
    gen = torch.Generator(device="cpu").manual_seed(404)
    basis = _orthonormal_basis(2, hidden, seed=24)
    layer_steering = _dispatch_layer(basis, 0.75, pre)

    raw_a = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    raw_b = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    scale_a = torch.tensor([[0.2], [0.0], [0.6], [1.0]], dtype=torch.float32)
    scale_b = torch.tensor([[0.9], [0.5], [0.0], [0.3]], dtype=torch.float32)

    monkeypatch.setattr(glm_decoder, "order_barrier", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "dma_gather_enqueue", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "stream_event_wait", lambda *_a, **_kw: None)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = False
    layer.row_shard_mla = True
    layer.mlp_quarters = mlp_quarters
    layer.has_carry = has_carry
    layer.contiguous_shards = False
    layer.shard_tokens = shard_tokens
    layer.half_tokens = shard_tokens
    layer.q_shard_tokens = q
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_cache_gather_a = _MockAsyncCR()
    layer.cr_cache_gather_b = _MockAsyncCR()
    layer.cache_gather_b = object()
    layer._sync_gather = lambda _op, x, _tok, **_kw: x
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer.stream_handle = 0
    layer._ev_handoff = SimpleNamespace(handle=0)
    layer._ev_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer.mlp_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer._op_layout = lambda _op: ((q, hidden), (hidden, 1), torch.bfloat16)
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)
    layer._finish_pipelined_ffn_quarters = lambda ffns, ffn_shs, carries, **_kw: (ffns, None, None)

    attend_iter = iter([raw_a, raw_b])
    layer.attention = SimpleNamespace(
        project_shard=lambda x: (x, x, x, torch.zeros((x.shape[0], 768), dtype=torch.bfloat16)),
        prepare_query_shard=lambda x, weights=None: x,
        start_query_shard=lambda *a, **kw: None,
        write_and_gather_pools=lambda x, _m: (x, torch.zeros(1)),
        finish_query_shard=lambda _p, qres, _g, weights=None: qres,
        start_select_shards=lambda *a, **kw: None,
        gather_slab=lambda _m, _end: torch.zeros(1),
        finish_select_shards=lambda *a, metadata=None: ((a[1], a[1]), (a[4], a[4])),
        attend_prepared_shard=lambda *a, **kw: _partial(next(attend_iter), layer_steering, kw.get("token_scale")),
    )

    if mlp_quarters:
        qt = torch.zeros((q, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            c = (qt, qt, qt)
            incoming = (qt, qt, qt, c, c, c, c)
            pending = (SimpleNamespace(handle=0), qt, qt)
        else:
            incoming = (qt, qt, qt, qt)
            pending = None
    else:
        ht = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            incoming = (ht, ht, ht, ht, ht, ht, ht)
            pending = (_MockAsyncCR(), ht)
        else:
            incoming = (ht, ht)
            pending = None

    pos = torch.arange(shard_tokens, dtype=torch.int32)
    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        pos_a=pos,
        pos_b=pos,
        pending_mlp_b=pending,
        scale_a=scale_a,
        scale_b=scale_b,
    )

    raw_chunks = (
        [*raw_a.split(q, dim=0), *raw_b.split(q, dim=0)]
        if mlp_quarters
        else [raw_a, raw_b]
    )
    expected_scales = (
        [*scale_a.split(q, dim=0), *scale_b.split(q, dim=0)]
        if mlp_quarters
        else [scale_a, scale_b]
    )
    assert len(seen_mlp_att) == len(raw_chunks)
    for got, raw, sc in zip(seen_mlp_att, raw_chunks, expected_scales):
        exp = _expected_attention(raw, layer_steering, sc)
        assert torch.equal(got.view(torch.uint16), exp.view(torch.uint16))


def test_glm53_sidecar_load_validates_hybrid_kda_mla_read_basis_widths(tmp_path: Path) -> None:
    basis = _orthonormal_basis(2, 4096, seed=71).to(torch.bfloat16)
    strength = torch.tensor([0.5, 0.25], dtype=torch.float32)
    # Swapped width: KDA layer 0 requires 8192 (reject 16384), MLA layer 3 requires 16384 (reject 8192).
    bad_kda = _write_sidecar(
        tmp_path / "bad_kda_width.safetensors",
        {
            "layers.0.basis": basis,
            "layers.0.strength": strength,
            "layers.0.read_basis": torch.ones((2, 16384), dtype=torch.bfloat16),
        },
    )
    with pytest.raises(ValueError, match="8192"):
        SteeringSidecar.load(bad_kda, torch.device("cpu"), hidden_size=4096, layer_count=45)

    bad_mla = _write_sidecar(
        tmp_path / "bad_mla_width.safetensors",
        {
            "layers.3.basis": basis,
            "layers.3.strength": strength,
            "layers.3.read_basis": torch.ones((2, 8192), dtype=torch.bfloat16),
        },
    )
    with pytest.raises(ValueError, match="16384"):
        SteeringSidecar.load(bad_mla, torch.device("cpu"), hidden_size=4096, layer_count=45)
