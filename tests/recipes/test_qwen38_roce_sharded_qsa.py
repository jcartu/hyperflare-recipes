# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 / Qwen4-35B RoCE sharded QSA preparation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from ignition.components import roce

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import (
    attention as qwen_attention,
    bootstrap as qwen_bootstrap,
    qsa_sharded,
)
from hyperflare_recipes.recipes.qwen38.attention import (
    PreparedAttention,
    QSAMetadata,
    QSAScratch,
    QSAState,
)
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.geometry import (
    QWEN4_35B_GEOMETRY,
    QWEN38_GEOMETRY,
    QwenGeometry,
)
from hyperflare_recipes.recipes.qwen38.qsa_sharded import (
    DECODE_GATHER_COLUMNS,
    DECODE_MAX_ROWS,
    PREFILL_GATHER_COLUMNS,
    PREFILL_MIN_ROWS,
    ROW_BLOCK,
    sharded_decode_max_rows,
    sharded_prefill_max_rows,
)
from ignition.preparation.scratch import ScratchArena


class _FakeRoceRuntime(roce.AllReduce):
    """Minimal RoCE runtime double satisfying isinstance(..., roce.AllReduce)."""

    def __init__(self, world_size: int = 2) -> None:
        self.world_size = world_size


def _config(
    *,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
    world_size: int = 2,
    max_active: int = 2,
    prefill_chunk: int = 4096,
    context: int = 8192,
    spans_hosts: bool = True,
) -> PreparationConfig:
    return PreparationConfig(
        context=context,
        geometry=geometry,
        parameters=replace(
            qwen_bootstrap._default_parameters(),
            max_concurrency=max_active,
            prefill_chunk=prefill_chunk,
        ),
        devices=(0,) * world_size if spans_hosts else tuple(range(world_size)),
        hosts=tuple(f"h{i}" for i in range(world_size)) if spans_hosts else None,
    )


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
@pytest.mark.parametrize(
    "world_size,max_active,prefill_chunk",
    [
        (2, 2, 8192),   # small concurrency: QSA prefill gather (8 MiB) dominates gather_bytes
        (2, 16, 8192),  # TP2 8K prefill
        (4, 2, 8192),   # TP4 small concurrency: QSA prefill gather (4 MiB) dominates gather_bytes
        (4, 16, 4096),  # TP4 4K prefill
    ],
)
def test_roce_collective_runtimes_size_and_wire_sharded_qsa(
    monkeypatch, geometry, world_size, max_active, prefill_chunk
):
    """RoCE multi-host _collective_runtimes sizes gather_bytes for QSA and wires decode/prefill channels."""
    cfg = _config(
        geometry=geometry,
        world_size=world_size,
        max_active=max_active,
        prefill_chunk=prefill_chunk,
        spans_hosts=True,
    )
    calls, fake_roce, storage = [], _FakeRoceRuntime(world_size=world_size), object()
    monkeypatch.setattr(
        qwen_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: calls.append(kwargs) or fake_roce,
    )
    for name in (
        "create_all_reduce_runtime",
        "create_prefill_dma_all_reduce_runtime",
        "create_all_gather_runtime",
        "create_result_broadcast_runtime",
    ):
        monkeypatch.setattr(qwen_bootstrap, name, lambda *a, **kw: pytest.fail("host ranks cannot use CUDA IPC"))

    runtimes = qwen_bootstrap._collective_runtimes(
        cfg,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=storage,
        geometry=geometry,
    )

    assert len(calls) == 1
    assert calls[0]["core_storage"] is storage
    expected_qsa_prefill = (prefill_chunk // world_size) * PREFILL_GATHER_COLUMNS * 2
    expected_qsa_decode = min(DECODE_MAX_ROWS, cfg.request_capacity) * DECODE_GATHER_COLUMNS * 2
    expected_vocab = cfg.request_capacity * (geometry.vocab_size // world_size) * 2
    assert calls[0]["gather_bytes"] == max(expected_vocab, expected_qsa_prefill, expected_qsa_decode, 64)
    if max_active == 2 and prefill_chunk == 8192:
        assert calls[0]["gather_bytes"] == expected_qsa_prefill

    assert runtimes.collective is fake_roce
    assert runtimes.prefill is fake_roce
    assert runtimes.vocabulary is fake_roce
    assert runtimes.result is fake_roce
    assert runtimes.qsa_decode_gather is fake_roce
    assert runtimes.qsa_prefill_gather is fake_roce


def test_roce_collective_runtimes_respect_qsa_eligibility_guards(monkeypatch):
    """Unaligned context, short or unaligned prefill chunks, TP1, and TP8 omit ineligible QSA channels."""
    calls: list[dict] = []
    fake_roce = _FakeRoceRuntime(world_size=2)
    monkeypatch.setattr(
        qwen_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: calls.append(kwargs) or fake_roce,
    )

    # Context not divisible by 64 * world_size disables decode QSA while preserving prefill row sharding.
    cfg_ctx = _config(world_size=2, max_active=2, prefill_chunk=4096, context=8192 + 64)
    rt_ctx = qwen_bootstrap._collective_runtimes(
        cfg_ctx, None, None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=None
    )
    assert rt_ctx.qsa_decode_gather is None
    assert rt_ctx.qsa_prefill_gather is fake_roce

    # Prefill chunk < 512 disables prefill QSA while preserving decode group sharding.
    cfg_short = _config(world_size=2, max_active=2, prefill_chunk=256, context=8192)
    rt_short = qwen_bootstrap._collective_runtimes(
        cfg_short, None, None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=None
    )
    assert rt_short.qsa_prefill_gather is None
    assert rt_short.qsa_decode_gather is fake_roce

    # TP4 prefill chunk not divisible by ROW_BLOCK * 4 (= 128) disables prefill QSA.
    cfg_unaligned = _config(world_size=4, max_active=2, prefill_chunk=512 + 64, context=8192)
    rt_unaligned = qwen_bootstrap._collective_runtimes(
        cfg_unaligned, None, None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=None
    )
    assert rt_unaligned.qsa_prefill_gather is None
    assert rt_unaligned.qsa_decode_gather is fake_roce

    # TP1 allocates no collectives at all.
    cfg_tp1 = PreparationConfig(context=8192, devices=(0,))
    rt_tp1 = qwen_bootstrap._collective_runtimes(
        cfg_tp1, None, None, coordinator=None, core_storage=None
    )
    assert all(channel is None for channel in rt_tp1)


def test_sharded_qsa_row_limit_helpers():
    """Single-source sharded QSA row-limit helpers enforce world size, alignment, and caps."""
    assert DECODE_GATHER_COLUMNS == 2048
    assert PREFILL_GATHER_COLUMNS == 1024
    assert sharded_decode_max_rows(context=8192, max_rows=256, world_size=2) == DECODE_MAX_ROWS
    assert sharded_decode_max_rows(context=8192, max_rows=16, world_size=4) == 16
    assert sharded_decode_max_rows(context=8192 + 64, max_rows=16, world_size=2) == 0
    assert sharded_decode_max_rows(context=8192, max_rows=16, world_size=1) == 0
    assert sharded_decode_max_rows(context=8192, max_rows=16, world_size=8) == 0

    assert sharded_prefill_max_rows(prefill_chunk_size=PREFILL_MIN_ROWS, world_size=2) == 256
    assert sharded_prefill_max_rows(prefill_chunk_size=4096, world_size=4) == 1024
    assert sharded_prefill_max_rows(prefill_chunk_size=PREFILL_MIN_ROWS - ROW_BLOCK, world_size=2) == 0
    assert sharded_prefill_max_rows(prefill_chunk_size=512 + 64, world_size=4) == 0
    assert sharded_prefill_max_rows(prefill_chunk_size=4096, world_size=8) == 0


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
def test_single_host_pcie_collective_runtimes_preserve_qsa_channels(monkeypatch, geometry):
    """Single-host PCIe _collective_runtimes still allocates dedicated DcpAllToAll QSA channels."""
    cfg = _config(geometry=geometry, world_size=2, max_active=4, prefill_chunk=4096, spans_hosts=False)
    gather_calls: list[tuple[dict, object]] = []

    def fake_all_gather(group, device, **kwargs):
        rt = SimpleNamespace(kind="pcie_all_gather", **kwargs)
        gather_calls.append((kwargs, rt))
        return rt

    monkeypatch.setattr(qwen_bootstrap, "create_roce_runtime", lambda *a, **kw: pytest.fail("unexpected RoCE call"))
    monkeypatch.setattr(qwen_bootstrap, "create_all_gather_runtime", fake_all_gather)
    for name in (
        "create_all_reduce_runtime",
        "create_prefill_dma_all_reduce_runtime",
        "create_result_broadcast_runtime",
    ):
        monkeypatch.setattr(qwen_bootstrap, name, lambda *a, **kw: SimpleNamespace(kind=name))

    runtimes = qwen_bootstrap._collective_runtimes(
        cfg,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
        geometry=geometry,
    )

    by_cols = {kwargs["columns"]: (kwargs, rt) for kwargs, rt in gather_calls}
    assert geometry.vocab_size in by_cols
    assert DECODE_GATHER_COLUMNS * 2 in by_cols
    assert PREFILL_GATHER_COLUMNS * 2 in by_cols
    decode_kwargs, decode_rt = by_cols[DECODE_GATHER_COLUMNS * 2]
    prefill_kwargs, prefill_rt = by_cols[PREFILL_GATHER_COLUMNS * 2]
    assert decode_kwargs["max_rows"] == min(DECODE_MAX_ROWS, cfg.request_capacity)
    assert prefill_kwargs["max_rows"] == 4096 // 2
    assert runtimes.qsa_decode_gather is decode_rt
    assert runtimes.qsa_prefill_gather is prefill_rt


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
@pytest.mark.parametrize("world_size", [2, 4])
def test_prepared_attention_disables_overlap_and_parallel_projections_on_roce(monkeypatch, geometry, world_size):
    """RoCE disables PreparedShardedQSA overlap and gates off ParallelProjections; PCIe overlap stays enabled."""

    class FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=12345)

    class FakeParallelProjections:
        @staticmethod
        def supports(*projections) -> bool:
            return True

        def __init__(self, main, auxiliary, *, session, workspace):
            self.projections = (main, auxiliary)

    fake_plan = SimpleNamespace(
        query=SimpleNamespace(max_speculative_tokens=7),
        request=lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setattr(qwen_attention.qsa, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(qwen_attention.qsa, "plan", lambda *a, **kw: fake_plan)
    monkeypatch.setattr(qwen_attention.qsa, "invocation_from_tensors", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_attention.qsa_fixtures, "input_factory", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_attention.paged_kv_write, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(qwen_attention.paged_kv_write, "plan", lambda *a, **kw: fake_plan)
    monkeypatch.setattr(qwen_attention, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_attention, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_attention, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(name=kw.get("name")))
    monkeypatch.setattr(qwen_attention, "ParallelProjections", FakeParallelProjections)
    monkeypatch.setattr(qsa_sharded.qsa, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(qsa_sharded.qsa, "plan", lambda *a, **kw: fake_plan)
    monkeypatch.setattr(qsa_sharded.qsa, "invocation_from_tensors", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_sharded, "sharded_score_workspace_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_sharded, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_sharded, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_sharded, "PreparedAllGather", lambda *a, **kw: SimpleNamespace(**kw))

    tokens = 8
    context = 512
    q_heads = geometry.num_attention_heads // world_size
    kv_heads = max(1, geometry.num_key_value_heads // world_size)
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=torch.nn.RMSNorm(256, eps=1e-6, dtype=torch.bfloat16),
        k_norm=torch.nn.RMSNorm(256, eps=1e-6, dtype=torch.bfloat16),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16)),
        ),
    )
    weights = {
        "qkv_proj": torch.zeros((q_heads * 512 + 2 * kv_heads * 256, geometry.hidden_size), dtype=torch.bfloat16),
        "indexer.index_qk_proj": torch.zeros((640, geometry.hidden_size), dtype=torch.bfloat16),
        "o_proj": torch.zeros((geometry.hidden_size, q_heads * 256), dtype=torch.bfloat16),
    }
    source = torch.zeros((tokens, geometry.hidden_size), dtype=torch.bfloat16)
    scratch = QSAScratch.allocate(
        tokens,
        torch.device("cpu"),
        world_size=world_size,
        q_heads=geometry.num_attention_heads,
        kv_heads=geometry.num_key_value_heads,
        hidden_size=geometry.hidden_size,
    )
    state = QSAState.allocate(pages=1, slots=2, device=torch.device("cpu"), draft_tokens=7, kv_heads=kv_heads)
    metadata = QSAMetadata.allocate(tokens=tokens, batch=1, context=context, device=torch.device("cpu"))
    rotary = SimpleNamespace(cos=torch.ones((context, 32)), sin=torch.zeros((context, 32)))
    arena = FakeArena()
    shard = TensorParallelShard(0, world_size)

    def build(*, runtime, mode):
        return PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=None,
            name=f"qsa_{mode}",
            draft_tokens=7,
            workspace=arena,
            projection_workspace=arena,
            max_cache_pages=8,
            shard=shard,
            qsa_gather_runtime=runtime,
            qsa_shard_mode=mode,
            coordinator=None,
        )

    roce_group = build(runtime=_FakeRoceRuntime(world_size=world_size), mode="group")
    assert roce_group.sharded is not None
    assert roce_group.sharded.overlap is False
    assert roce_group.sharded.stream is None
    assert roce_group.sharded.stream_handle == 0
    assert roce_group.parallel_projections is None
    assert roce_group.sharded.send_shape == (tokens, DECODE_GATHER_COLUMNS)

    pcie_group = build(runtime=SimpleNamespace(world_size=world_size), mode="group")
    assert pcie_group.sharded is not None
    assert pcie_group.sharded.overlap is True
    assert pcie_group.sharded.stream is not None
    assert pcie_group.sharded.stream_handle == 12345
    assert isinstance(pcie_group.parallel_projections, FakeParallelProjections)

    # Row-split prefill never enables overlap or parallel_projections even on PCIe.
    row_tokens = ROW_BLOCK * world_size
    row_source = torch.zeros((row_tokens, geometry.hidden_size), dtype=torch.bfloat16)
    row_scratch = QSAScratch.allocate(
        row_tokens,
        torch.device("cpu"),
        world_size=world_size,
        q_heads=geometry.num_attention_heads,
        kv_heads=geometry.num_key_value_heads,
        hidden_size=geometry.hidden_size,
    )
    row_metadata = QSAMetadata.allocate(tokens=row_tokens, batch=1, context=context, device=torch.device("cpu"))
    pcie_row = PreparedAttention(
        module,
        weights,
        row_source,
        row_scratch,
        state,
        row_metadata,
        rotary,
        session=None,
        name="qsa_row",
        draft_tokens=7,
        workspace=arena,
        projection_workspace=arena,
        max_cache_pages=8,
        shard=shard,
        qsa_gather_runtime=SimpleNamespace(world_size=world_size),
        qsa_shard_mode="row",
        coordinator=None,
    )
    assert pcie_row.sharded is not None
    assert pcie_row.sharded.overlap is False
    assert pcie_row.sharded.stream is None
    assert pcie_row.sharded.stream_handle == 0
    assert pcie_row.parallel_projections is None
    assert pcie_row.sharded.send_shape == (row_tokens // world_size, PREFILL_GATHER_COLUMNS)


def test_sharded_qsa_multi_chunk_empty_rows_preserve_canonical_carry(monkeypatch):
    """Follow-up chunks use prepared skip variants and preserve rows with no new groups."""
    rows, batch, group_budget, score_chunk_groups = 2, 1, 2, 4
    score_width = score_chunk_groups + group_budget
    block = qsa_sharded._STABLE_TOPK_BLOCK
    stable_blocks = (score_width + block - 1) // block
    count_nbytes = rows * stable_blocks * torch.int32.itemsize
    stable_nbytes = (
        2 * count_nbytes
        + rows * group_budget * (torch.float32.itemsize + torch.int32.itemsize)
        + rows * (torch.float32.itemsize + torch.int32.itemsize)
    )
    index_query = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    request_ids = torch.zeros((rows,), dtype=torch.int64)
    query_positions = torch.tensor([5, 1], dtype=torch.int64)
    rope_positions = query_positions[:, None].expand(-1, 3).contiguous()
    sequence_lengths = torch.tensor([6], dtype=torch.int32)
    canonical_values = torch.full((rows, group_budget), -torch.inf)
    canonical_ids = torch.full((rows, group_budget), -1, dtype=torch.int32)
    radix_values = torch.full_like(canonical_values, -torch.inf)
    radix_ids = torch.full_like(canonical_ids, -1)
    support = {
        "stage_topk_carry/offset-4/skip-1",
        "score_representatives/offset-0/reuse-0/skip-0",
        "score_representatives/offset-4/reuse-1/skip-1",
        "topk_groups/skip-0",
        "topk_groups/skip-1",
    }
    binding = SimpleNamespace(
        state=SimpleNamespace(
            caps=SimpleNamespace(device=torch.device("cpu"), max_groups=8, group_budget=group_budget),
            programs=SimpleNamespace(support=support),
            abi={
                "operands": {
                    "index_query": {"dtype": "bfloat16", "strides": index_query.stride()},
                    "request_ids": {"dtype": "int64", "strides": request_ids.stride()},
                    "rope_positions": {"dtype": "int64", "strides": rope_positions.stride()},
                }
            },
            workspace_q_rows=rows,
            score_chunk_groups=score_chunk_groups,
            num_score_chunks=2,
            score_workspace_width=score_width,
            _layout=SimpleNamespace(topk_offset_bytes=0, topk_nbytes=stable_nbytes),
        ),
        prepared_index_query=index_query,
        scores=torch.full((rows, score_width), -torch.inf),
        eligible_group_counts=torch.tensor([6, 2], dtype=torch.int32),
        merge_lengths=torch.zeros((rows,), dtype=torch.int32),
        topk_values=canonical_values,
        topk_group_ids=canonical_ids,
        topk_values_b=radix_values,
        topk_group_ids_b=radix_ids,
    )
    sharded = object.__new__(qsa_sharded.PreparedShardedQSA)
    sharded.select_plan = object()
    sharded.local_rows = rows
    sharded.batch = batch
    sharded.inactive_raw_slots = torch.full((batch,), -1, dtype=torch.int64)
    sharded.mode = "row"

    monkeypatch.setattr(qsa_sharded.qsa, "bind", lambda *args, **kwargs: binding)
    monkeypatch.setattr(qsa_sharded, "launch_prepare_index_query", lambda **kwargs: None)

    current_group_offset = 0

    def require_program(kwargs, key):
        if key not in kwargs["_prepared"]:
            raise RuntimeError(f"prepared QSA support programs are missing {key!r}")

    def stage_topk_carry(**kwargs):
        nonlocal current_group_offset
        current_group_offset = kwargs["group_offset"]
        skip = bool(kwargs.get("skip_empty_merge", False))
        require_program(kwargs, f"stage_topk_carry/offset-{current_group_offset}/skip-{int(skip)}")
        active = binding.eligible_group_counts > current_group_offset if skip else torch.ones(rows, dtype=torch.bool)
        target = binding.scores[:, current_group_offset : current_group_offset + group_budget]
        target[active] = kwargs["prior_values"][active]

    def score_representatives(**kwargs):
        nonlocal current_group_offset
        current_group_offset = kwargs["group_offset"]
        reuse = bool(kwargs.get("reuse_eligible", False))
        skip = bool(kwargs.get("skip_empty_merge", False))
        require_program(
            kwargs,
            f"score_representatives/offset-{current_group_offset}/reuse-{int(reuse)}/skip-{int(skip)}",
        )
        lengths = torch.minimum(
            torch.clamp(binding.eligible_group_counts - current_group_offset, min=0),
            torch.tensor(kwargs["group_count"], dtype=torch.int32),
        )
        if skip:
            lengths[binding.eligible_group_counts <= current_group_offset] = -1
        binding.merge_lengths.copy_(lengths)
        for row in range(rows):
            if binding.merge_lengths[row] >= 0:
                binding.scores[row, :group_budget] = torch.tensor(
                    [current_group_offset + 2.0, current_group_offset + 1.0]
                )

    def topk_groups(**kwargs):
        skip = bool(kwargs.get("skip_negative_lengths", False))
        require_program(kwargs, f"topk_groups/skip-{int(skip)}")
        for row in range(rows):
            if skip and binding.merge_lengths[row] < 0:
                continue
            kwargs["topk_values"][row] = binding.scores[row, :group_budget]
            kwargs["topk_group_ids"][row] = torch.tensor(
                [current_group_offset, current_group_offset + 1]
            )

    def stabilize_topk(**kwargs):
        radix = kwargs.get("radix_topk_values", kwargs["topk_values"])
        for row in range(rows):
            if kwargs["merge_lengths"][row] < 0:
                continue
            candidates = sorted(
                zip(
                    kwargs["topk_values"][row].tolist() + radix[row].tolist(),
                    kwargs["topk_group_ids"][row].tolist() + radix_ids[row].tolist(),
                ),
                key=lambda candidate: (-candidate[0], candidate[1]),
            )[:group_budget]
            kwargs["topk_values"][row] = torch.tensor([candidate[0] for candidate in candidates])
            kwargs["topk_group_ids"][row] = torch.tensor([candidate[1] for candidate in candidates])

    monkeypatch.setattr(qsa_sharded, "launch_stage_topk_carry", stage_topk_carry)
    monkeypatch.setattr(qsa_sharded, "launch_score_representatives_tiled", score_representatives)
    monkeypatch.setattr(qsa_sharded, "launch_topk_groups", topk_groups)
    monkeypatch.setattr(qsa_sharded, "launch_stabilize_topk", stabilize_topk)

    cache = torch.zeros((1,), dtype=torch.uint8)
    table = torch.zeros((batch, 1), dtype=torch.int32)
    send = torch.full((rows, group_budget), -99, dtype=torch.int32)
    reads = (
        cache, cache, cache, cache,
        query_positions, rope_positions, query_positions,
        cache, cache, cache, cache, cache, cache,
        table, table, cache, cache,
        index_query, request_ids, query_positions, rope_positions, sequence_lengths,
    )
    sharded.run_select(reads, send, torch.zeros((stable_nbytes,), dtype=torch.uint8))

    assert binding.merge_lengths.tolist() == [2, -1]
    assert canonical_ids.tolist() == [[4, 5], [0, 1]]
    assert send.tolist() == [[4, 5], [0, 1]]
