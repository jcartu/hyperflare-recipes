# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for packed verification, recursive selection and hyperconnection dispatch."""

from dataclasses import fields, replace
import inspect
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.preparation import rank_group
from hyperflare_recipes.components import markov_sampling, parallel_draft
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41 import recipe


@pytest.mark.parametrize("capability, concurrency, override, expected", [
    ((12, 0), 32, None, 512), ((12, 0), 64, None, 512),
    ((12, 0), 64, 128, 128), ((12, 0), 64, 256, 256), ((12, 0), 32, 96, 96),
    ((12, 0), 16, None, 128), ((12, 1), 64, None, 128), ((10, 3), 32, None, 128),
])
def test_verification_catalog_and_export_metadata(monkeypatch, capability, concurrency, override, expected):
    model = resolve("deepseek-v4.1-flash")
    flags = ["export", model.checkpoint.alias, "--max-concurrency", str(concurrency)]
    if override is not None:
        flags.extend(["--speculative-token-capacity", str(override)])
    params = preparation.resolve_parameters(model, parse_args(flags, recipes=recipes()))
    devices = tuple(planning.Gpu(i, "GPU", str(i), 128 << 30, 120 << 30, capability) for i in range(4))
    plan = planning.fit(model.recipe, model.checkpoint, devices, parameters=params)
    assert plan.speculative_token_capacity == plan.speculation.token_capacity == expected
    assert params.speculation.token_capacity == (override or 128)
    assert model.recipe.speculation.token_capacity == 128
    monkeypatch.setattr(rank_group, "prepare_group", lambda snapshot, config, *args, **kwargs: config)
    config = recipe.prepare("checkpoint", plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert config.speculative_token_capacity == expected
    assert config.decode_tokens == min(expected, concurrency * 8)
    assert (concurrency, config.decode_tokens) in config.packed_speculative_shapes
    assert len(config.packed_speculative_shapes) <= params.speculation.graph_budget
    assert config.pcie_all_reduce_tokens >= 5 * config.decode_tokens
    assert plan.to_dict()["speculative_token_capacity"] == expected
    context = plan.parameter_context
    entries = {k: value for k, _, value in plan.parameters.manifest_parameters(context)}
    assert entries["speculation.token_capacity"] == expected
    args = plan.parameters.reproduction_args(context)
    assert args[args.index("--speculative-token-capacity") + 1] == str(expected)
    assert f"speculative token capacity {expected}" in plan.parameters.status_parts(context)


@pytest.mark.parametrize("batch", [32, 64])
def test_sm120_mixed_shapes_and_benchmark_plan_capacity(batch):
    from ignition.components.capacity import mixed_shapes
    from ignition.errors import UsageError
    from ignition.parameters import MixedPrefillParameters
    from ignition.preparation.selection import BenchmarkSelection

    model = resolve("deepseek-v4.1-flash")
    devices = tuple(planning.Gpu(i, "GPU", str(i), 128 << 30, 120 << 30, (12, 0)) for i in range(4))
    params = replace(model.recipe.parameters, max_concurrency=batch)
    mixed = planning.fit(model.recipe, model.checkpoint, devices,
                         parameters=replace(params, mixed_prefill=MixedPrefillParameters(enabled=True)))
    assert mixed.speculation.token_capacity == mixed.speculative_token_capacity == 512
    assert mixed.mixed_shapes == tuple((True, b, w, p) for b, w, p in
        mixed_shapes(batch, mixed.prefill_chunk, mixed.speculation.widths, 512))
    assert any((b, w) == (batch, 8) for _, b, w, _ in mixed.mixed_shapes)
    assert mixed.to_dict()["mixed_shapes"] == mixed.mixed_shapes

    # Isolate Plan's capacity check. Ignition's CLI selection stops at eight
    # requests and the production recipe does not offer standalone benchmarks.
    class WideRound(BenchmarkSelection):
        def __post_init__(self):
            assert self.batches == (batch,) and self.width == 8

    benchmark = replace(model.recipe, benchmark_world_sizes=(len(devices),))
    selection = WideRound(batches=(batch,), width=8)
    plan = planning.fit(benchmark, model.checkpoint, devices, parameters=params)
    selected = replace(plan, benchmark_selection=selection)
    assert selected.speculative_token_capacity == 512
    assert selected.to_dict()["benchmark_selection"]["speculative_round_shapes"] == ((batch, 8, batch * 8),)
    limited = planning.fit(benchmark, model.checkpoint, devices, parameters=params,
                           explicit_flags=frozenset({"--speculative-token-capacity"}))
    with pytest.raises(UsageError, match="exceed the speculative token capacity"):
        replace(limited, benchmark_selection=selection)


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("lengths", [(1, 8, 0, 4, 2, 0, 5, 0), (0,) * 8, (8,) * 8])
def test_packed_context_matches_live_rectangular_rows(lengths, offset):
    rows, width, hidden = 8, 8, 1031
    limits = torch.tensor(lengths, dtype=torch.int32)
    tokens = torch.arange(rows * width).view(rows, width)
    metadata = Metadata.pack(torch.arange(rows) * 20, limits, torch.arange(rows),
        torch.zeros((rows, 2), dtype=torch.int32), tokens, torch.tensor([rows], dtype=torch.int32),
        token_capacity=64, sample_count=64, max_query_tokens=width)
    source = torch.arange(rows * width * hidden).view(rows, width, hidden).bfloat16()
    features = {"head_hidden": source}
    expected = torch.zeros((64, hidden), dtype=source.dtype)
    live = [(i, max(0, j - 1 + offset)) for i, length in enumerate(lengths) for j in range(length)]
    for token, (lane, step) in enumerate(live):
        expected[token] = source[lane, step]
    actual = parallel_draft.gather_packed_draft_ctx(features, metadata, batch=rows, logit_offset=offset)
    assert torch.equal(actual, expected)
    dense = parallel_draft.align_proposal_draft_ctx(features, batch=rows, width=width,
        logit_offset=offset, active=limits > 0, query_lengths=limits)
    mask = (torch.arange(width)[None, :] < limits[:, None]).flatten()
    assert torch.equal(dense[mask], expected[:len(live)])
    assert not dense[~mask].count_nonzero()
    # Run the actual masked gather, including the second partially filled tile.
    out = torch.full_like(expected, float("nan"))
    InterpretedFunction(parallel_draft._pack_draft_context.fn)[(64, 2)](
        source, metadata.requests, metadata.positions, metadata.query_start_loc, out,
        source.stride(0), source.stride(1), width, hidden, offset, 1024)
    assert torch.equal(out, expected)


def test_skipped_markov_steps_do_not_read_poisoned_scores():
    # Nested Triton reductions must also be imported under the interpreter.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True, timeout=60,
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))


def _check_markov_prefixes():
    b, d = 8, 3
    limits = torch.tensor([4, 3, 2, 1, 0, 2, 0, 3], dtype=torch.int32)
    keep = torch.arange(d)[None, :] + 1 < limits[:, None]
    scores = torch.arange(b * d * 16, dtype=torch.float32).view(b, d, 16) / 4
    expected = scores.softmax(2)
    expected[~keep] = torch.nn.functional.one_hot(torch.tensor(0), 16).float()
    scores[~keep] = float("nan")
    tiles = scores.view(b, d, 2, 8)
    mx = tiles.amax(3)
    sums = (tiles - mx.unsqueeze(3)).exp().sum(3)
    tokens = torch.full((b, d), -1, dtype=torch.int64)
    valid = torch.ones((b, d), dtype=torch.bool)
    maxima, totals = torch.full((b, d), float("nan")), torch.full((b, d), float("nan"))
    args = (limits, torch.arange(b, dtype=torch.int32), torch.ones(b, dtype=torch.int64),
            torch.tensor([b], dtype=torch.int32), torch.ones(b, dtype=torch.int64), torch.ones(b, dtype=torch.int32))
    opts = dict(DEPTH=d, BLOCKS=2, PAD=2, CAPACITY=b, BATCH=b, RUNNING=1)
    bad = torch.zeros_like(mx, dtype=torch.bool)
    best = torch.tensor([7, 15]).repeat(b, 1)
    for step in range(1, d):
        markov_sampling._resolve_prev_kernel[(b,)](None, tokens, mx, bad, mx[:, step - 1].contiguous(),
                                                  best, *args, V=16, STEP=step, **opts)
    markov_sampling._reduce_lse_kernel[(b, d)](mx, sums, bad, mx[:, -1].contiguous(), best, tokens,
        valid, maxima, totals, *args, ACTIVE_DEPTH=d, **opts)
    assert torch.equal(valid, keep)
    assert torch.equal(tokens, keep.long() * 15)
    masses = torch.full((b, d, 2), float("nan"))
    markov_sampling._normalize_fast[(2, b, d)](
        scores, maxima, totals, valid, masses, V=16, DEPTH=d, BLOCK=8, BLOCKS=2, HAS_MASSES=True)
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(masses, expected.view(b, d, 2, 8).sum(-1))


def test_mtp_prepares_int64_draft_selection_before_capture(monkeypatch):
    import triton
    from b12x import preparation as b12x_preparation
    from b12x.attention import qsa
    from b12x.attention.qsa import _contract, _draft_selection
    from b12x.preparation import coalesce_requests, plan_compile_jobs
    from ignition.preparation.tuning import RecordedPreparationSession
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.recipes.qwen38 import attention
    from hyperflare_recipes.recipes.qwen38.draft_state import DraftMetadata

    device = torch.device("cpu")
    batch, tail = 3, 5
    metadata = DraftMetadata(tokens=batch, rows=batch, context=128, device=device).qsa
    scratch = attention.QSAScratch.allocate(batch, device)
    state = attention.QSAState.allocate(pages=3, slots=4, device=device, draft_tokens=tail)
    rotary = attention.RotaryTables(torch.ones(128, 32), torch.zeros(128, 32), torch.arange(32))
    module = SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=torch.nn.RMSNorm(256, eps=1e-6), k_norm=torch.nn.RMSNorm(256, eps=1e-6),
        indexer=SimpleNamespace(q_layernorm=torch.nn.RMSNorm(128), k_layernorm=torch.nn.RMSNorm(128)))
    weights = {key: object() for key in ("qkv_proj", "indexer.index_qk_proj", "o_proj")}

    def cpu_caps(**kwargs):
        # Validate the actual QSA geometry, then bind its tensor views on CPU.
        caps = _contract.Caps(**dict(kwargs, device="cuda:0"))
        object.__setattr__(caps, "device", device)
        return caps

    monkeypatch.setattr(qsa, "Caps", cpu_caps)
    monkeypatch.setattr(attention, "QuantizedProjection", Mock())
    kernel = _draft_selection._prepare_kernel
    warmed = Mock()
    monkeypatch.setattr(kernel, "warmup", warmed)
    loaded = Mock()
    monkeypatch.setattr(attention, "load_programs", loaded)

    def build(name, reuse):
        return attention.PreparedAttention(module, weights, torch.zeros_like(scratch.output), scratch, state, metadata,
            rotary, session=session, name=name, draft_tokens=tail, draft_reuse=reuse)

    with RecordedPreparationSession(device=device, checkpoint="qwen-mtp", workload_schema="qsa-selection",
                                    numerical_policy="default") as session:
        build("target", False)
        op = build("mtp", True)
        target = session._recorded_requests["target.qsa"]
        request = session._recorded_requests["mtp.qsa"]
        assert coalesce_requests((target, request)) == ((target,), (request,))
        for owner, symbol in ((b12x_preparation, "plan_compile_jobs"), (qsa, "DraftSelectionReuse"),
                              (qsa, "draft_selection_plan"), (_draft_selection, "_prepare_kernel")):
            with monkeypatch.context() as patch:
                patch.setattr(owner, symbol, None)
                ordinary = build(symbol, True)
                assert ordinary.draft_reuse is None
                fallback = session._recorded_requests[f"{symbol}.qsa"]
                assert coalesce_requests((target, fallback)) == ((target, fallback),)
        assert isinstance(op.draft_reuse, qsa.DraftSelectionReuse)
        assert op.draft_reuse.source_rows.dtype == torch.int64
        assert op.draft_reuse.source_rows.shape == (batch,)
        warmed.assert_not_called()
        config = op.plan.contract.default_config(op.plan.query, None)
        caps = cpu_caps(**vars(_contract._caps_from_query(op.plan.query, ordinal=0)))
        request.prepare_call(_contract._materialize(caps, op.plan.query.abi, config))
        loaded.assert_called_once_with(warmed.return_value)
        args, options = warmed.call_args
        assert args[2] is op.draft_reuse.source_rows
        assert args[4] is metadata.request_ids and args[4].dtype == torch.int64
        assert args[5] is metadata.query_positions and args[7:] == (batch, batch, batch)
        constants = dict(WIDTH=2051, TAIL=tail, DCP_SIZE=1, DCP_RANK=0, CP_INTERLEAVE=1, BLOCK=4096)
        assert options == dict(constants, grid=(batch,), num_warps=4)
        # Compiler-worker and materialization keys must match the raw b12x launch.
        job = plan_compile_jobs(op.plan, config, session.device)[-1]
        job.invoke()
    assert warmed.call_args.kwargs == options
    types = {torch.int32: "*i32", torch.int64: "*i64"}
    signature = [types[getattr(arg, "dtype", arg)] for arg in args[:7]] + ["i32"] * 3
    assert signature == [types[arg] for arg in warmed.call_args.args[:7]] + ["i32"] * 3
    source = ASTSource(fn=kernel, signature=dict(zip(kernel.arg_names, signature)), constexprs=constants)
    binary = triton.compile(source, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    assert binary.asm["cubin"]


@pytest.mark.parametrize("reuse", [True, False])
def test_recursive_mtp_uses_first_packed_selection_only_within_round(monkeypatch, reuse):
    """Run real b12x recording and causal-tail kernels on CPU across changing row maps."""
    from b12x.attention import qsa
    from b12x.attention.qsa import _contract, _draft_selection
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38 import attention, mtp
    from hyperflare_recipes.recipes.qwen38.draft_state import DraftMetadata

    device = torch.device("cpu")
    batch, width, tail = 3, 2051, 7
    caps = SimpleNamespace(device=device, q_heads=1, head_dim=256, max_batch=batch,
        max_speculative_tokens=tail, dcp_size=1, dcp_rank=0, cp_kv_cache_interleave_size=1)
    state = SimpleNamespace(caps=caps, _layout=SimpleNamespace(draft_positions_offset_bytes=0))
    plan = Mock(spec=_contract.Plan)
    layout = qsa.DraftSelectionPlan(device, batch, width)
    projections, scores, attended = [], [], []

    def bind(prepared, **kwargs):
        assert prepared is plan
        inspect.signature(_contract._bind_materialized).bind(state, plan=prepared, **kwargs)
        values = {f.name: None for f in fields(qsa.Binding)}
        values.update(kwargs)
        values.update(state=state, plan=plan, _record_draft_enabled=True)
        return qsa.Binding(**values)

    def score(binding, **inputs):
        scores.append(inputs["query_positions"].tolist())
        if reuse:
            assert binding.draft_selection.num_source_rows.item() == 0
        else:
            assert binding.draft_selection is None
        binding.selected_positions.fill_(-1)
        binding.selected_positions[:, 0].copy_(inputs["query_positions"] - 2)
        binding.output.zero_()
        return binding.output

    def attend(binding, *, query, query_positions, request_ids, reuse):
        assert reuse
        selected = binding.scratch.view(torch.int32).view(batch, width + tail)
        attended.append(selected[:, [0, width, width + 1]].tolist())
        binding.output.zero_()
        return binding.output

    def interpret(kernel, grid, *args, **kwargs):
        InterpretedFunction(kernel.fn)[grid](*args, **kwargs)

    monkeypatch.setattr(_draft_selection, "_launch_triton", interpret)
    monkeypatch.setattr(_contract, "_run", score)
    monkeypatch.setattr(_contract, "_run_attention", attend)
    monkeypatch.setattr(qsa, "bind", bind)
    selection_plan = Mock(return_value=layout)
    monkeypatch.setattr(qsa, "draft_selection_plan", selection_plan)
    op = object.__new__(attention.PreparedAttention)
    op.tokens, op.q_heads = batch, 1
    op.plan = plan
    op.draft_reuse = qsa.DraftSelectionReuse(torch.arange(batch)) if reuse else None
    op.workspace = torch.empty(batch * (width + tail) * 4, dtype=torch.uint8)
    op.sharded = op.sparse = op.concurrent = op.parallel_projections = None
    op.cache_only = False
    op.projections = {}
    op.binding_kwargs = {**vars(attention.QSAState.allocate(pages=3, slots=4, device=device,
                                                          draft_tokens=tail, kv_heads=1))}
    op.binding_kwargs.update({name: torch.ones(1) for name in (
        "main_block_table", "compressed_block_table", "raw_state_slot_ids", "output", "selected_positions",
        "index_q_norm_weight", "index_k_norm_weight", "rope_cos", "rope_sin")})
    session = Mock(spec=RecordedPreparationSession)
    op.functional(session=session)
    selection_plan.assert_not_called()
    session.register_finalizer.call_args.args[0]()
    if reuse:
        selection_plan.assert_called_once_with(plan)

    def project(key, source, encoded):
        projections.append(key)
        return torch.zeros((batch, 640), dtype=torch.bfloat16)

    op._call_input_proj = project
    op._prepare_qkv_and_write_kv_runtime = lambda x, m: torch.zeros((batch, 1, 256), dtype=x.dtype)
    op._project_output_runtime = lambda out, proj, m: out[:, 0]
    draft = object.__new__(mtp.PreparedMTP)
    draft.attention, draft.cache_only, draft.reductions = op, False, ()
    draft.embedding = lambda *, token_ids: token_ids
    draft.feedback = lambda ids, hidden: hidden
    draft.attn_hc = SimpleNamespace(mix_runtime=lambda x: (x, None),
        combine_norm_runtime=lambda x, block, injection: (x, block))
    draft.mlp_hc = SimpleNamespace(mix_runtime=lambda x, norm: (norm, None),
        combine_runtime=lambda x, block, injection: x)
    draft.moe = draft.lm_head = lambda x: x
    draft.final_mixer = SimpleNamespace(mix_runtime=lambda x: (x, None))
    meta = DraftMetadata(tokens=batch, rows=batch, context=128, device=device, residual_width=256).functional()
    for first, later in (([1, 0, 1], [0, 0, 1]), ([0, 1, 1], [0, 1, 0])):
        anchors = None
        for i, lengths in enumerate((first, later, later)):
            packed = meta.set(torch.arange(batch), torch.tensor(lengths), torch.tensor([9, 19, 29]) + i,
                torch.arange(batch), torch.zeros((batch, 256), dtype=torch.bfloat16),
                torch.zeros((batch, 3), dtype=torch.int64), torch.zeros((batch, 2), dtype=torch.int32), capacity=1)
            _, anchors = mtp.draft_step(draft, packed, anchors)
    if reuse:
        assert scores == [[9, 29, -1], [19, 29, -1]]
        assert [rows[0] for rows in attended] == [[27, 30, -1], [27, 30, 31], [17, 20, -1], [17, 20, 21]]
        assert all(rows[1:] == [[-1] * 3] * 2 for rows in attended)
    else:
        assert len(scores) == 6 and not attended
    assert projections.count("indexer.index_qk_proj") == len(scores)
    assert projections.count("qkv_proj") == 6


def test_dflash_target_keeps_exact_verification_rows():
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedTargetState

    target = object.__new__(PreparedTargetState)
    target.rows = 3
    target.owner = SimpleNamespace(inputs=SimpleNamespace(row_slot_ids=torch.tensor([2, 0, 1])),
        previous_accepted=torch.tensor([1, 3, 2]), requests=SimpleNamespace(capacity=3),
        pool=SimpleNamespace(reserved_region=lambda _: torch.zeros(4, 1, dtype=torch.int64)))
    target.token_state = SimpleNamespace(gather=lambda: (None, None, torch.zeros(3, 2), None))
    m = Metadata.pack(torch.tensor([7, 41, 63]), torch.tensor([2, 0, 3]), torch.tensor([1, 2, 3]),
        torch.tensor([[0, 1], [2, 3], [4, 5]]), torch.arange(9).view(3, 3), torch.tensor([3]),
        token_capacity=6, sample_count=9, max_query_tokens=3)
    q = target.begin_runtime(m).qsa
    assert q.request_ids.tolist() == [0, 0, 2, 2, 2, -1]
    assert q.query_positions.tolist() == [7, 8, 63, 64, 65, -1]
    assert q.num_accepted_tokens.tolist() == [2, 1, 3]
    assert q.slot_mapping.tolist() == [7, 8, 319, 320, 321, -1]


@pytest.mark.parametrize("cap, limit", [((12, 0), 256), ((12, 1), 64), ((10, 3), 32)])
def test_decode_group_limits(monkeypatch, cap, limit):
    from hyperflare_recipes.components import hyperconnection_decode_pdl as pdl

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: cap)
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _: 188)
    device = torch.device("cuda:0")
    assert pdl.decode_combine_mix_pdl_max_tokens(device) == limit
    down = torch.empty((324, 10240), device="meta", dtype=torch.bfloat16)
    up = torch.empty((10240, 320), device="meta", dtype=torch.bfloat16)
    for n in (32, 33, 64, 65, 127, 128, 129, 192, 193, 255, 256, 257):
        ok = pdl.supports_decode_combine_mix_pdl(n, n, 2560, 320, down, up, device)
        assert ok == (cap[0] == 12 and n <= limit)
        if ok and n > 32:
            down_op = pdl.DownDsmem16Pdl(max_rows=n)
            gate = pdl.GateNoSyncPdl(max_rows=n)
            assert (down_op.warps + 1) * down_op.max_m_tiles * 128 * 4 <= 36 * 1024
            assert gate.grid_x * gate.warps * 4 == 2560
            for op in (down_op, gate):
                rows = [group * 64 + i for group in range(op.row_groups) for i in range(op.max_m_tiles * 8)]
                assert [row for row in rows if row < n] == list(range(n))


@pytest.mark.parametrize("tokens", [2048, 4096])
@pytest.mark.parametrize("hidden, rank", [(2048, 256), (2560, 320)])
def test_prefill_mxfp8_requires_full_width_single_rank_gate(monkeypatch, tokens, hidden, rank):
    from hyperflare_recipes.components.hyperconnection_combine import supports_tiled_combine_down
    from hyperflare_recipes.recipes.qwen38.hyperconnection import supports_hc_mxfp8

    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    weight = torch.empty((rank + 4, 4 * hidden), device="meta", dtype=torch.bfloat16)
    assert supports_tiled_combine_down(tokens, tokens, rank, weight, device, has_next_injection=True)
    assert not supports_tiled_combine_down(tokens, tokens, rank, weight[:-1], device, has_next_injection=True)
    assert not supports_tiled_combine_down(tokens, tokens - 1, rank, weight, device)
    assert supports_hc_mxfp8(tokens, hidden, rank, device)
    assert not supports_hc_mxfp8(tokens + 1, hidden, rank, device)
    assert not supports_hc_mxfp8(tokens, hidden, rank // 2, device)
    for world in (2, 4):
        runtime = SimpleNamespace(algorithm="oneshot", single_channel=True, device=device,
                                  world_size=world, rank=world - 1)
        assert not supports_hc_mxfp8(tokens, hidden, rank, device, runtime=runtime)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    assert supports_hc_mxfp8(tokens, hidden, rank, device) == (tokens >= 4096)


@pytest.mark.parametrize("world", [2, 4])
def test_peer_reduction_requires_two_live_slots_and_consistent_rank(monkeypatch, world):
    from b12x.norm.mhc import _split_lagged
    from hyperflare_recipes.components.mhc_overlap import PreparedFusedMhcAllReducePostYNorm
    from tests.components.test_fused_mhc_allreduce_wiring import _MockPCIeAllReduceRuntime

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(_split_lagged, "_available_sm_count", lambda *args, **kw: 188)
    monkeypatch.setattr(_split_lagged, "_device_sm_count", lambda _: 188)
    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=world - 1, device="cuda:0")
    state = runtime.channel._state

    def fits():
        return PreparedFusedMhcAllReducePostYNorm.fits(runtime, 64, 5120, torch.bfloat16,
                                                      device=torch.device("cuda:0"))

    assert fits()
    for owner, field, value in (
        (runtime, "rank", world), (runtime.channel, "rank", 0), (state, "rank", 0),
        (runtime, "world_size", 3), (runtime, "single_channel", False),
        (runtime.channel, "_eager_ptrs", None), (state, "eager_ptrs", None),
        (state, "signal_table_address", 0), (state, "signal_ptrs", (0,) * world),
        (state, "eager_tables", (0x100000, 0)), (state, "eager_tables", (0x100000, 0x100081)),
        (state, "eager_buffer_bytes", 5120), (state, "plain_payload_ready_region_packs", 0),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, field, value)
            assert not fits(), field
    assert state.eager_slot == 0
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    assert not fits()


if __name__ == "__main__":
    _check_markov_prefixes()
