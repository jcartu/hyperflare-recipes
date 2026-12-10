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
from tests.lora_adapters import write_q_proj_adapters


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
    monkeypatch.setattr("b12x.comm.pcie.DmaAllReduce", lambda **kw: object())
    for name in ("create_all_reduce_runtime", "create_result_broadcast_runtime"):
        monkeypatch.setattr(qwen_bootstrap, name, lambda *a, **kw: object())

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


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("slots, offload, extents, tokens, expect_dma", [
    pytest.param(None, False, None, 512, False, id="short-prefill"),
    pytest.param(None, False, None, 1024, True, id="base-at-threshold"),
    pytest.param(0, False, None, 4096, True, id="resident-default"),
    pytest.param(3, False, "shared", 1024, True, id="resident-shared-extents"),
    pytest.param(2, False, None, 1024, False, id="tiered-adapters"),
    pytest.param(None, True, "shared", 4096, False, id="tiered-experts"),
    pytest.param(2, True, "shared", 4096, False, id="both-transfer-channels"),
])
def test_single_host_prefill_transport(tmp_path, monkeypatch, world_size, slots, offload, extents, tokens, expect_dma):
    from b12x.comm import pcie

    cfg = _config(world_size=world_size, max_active=2, prefill_chunk=tokens, spans_hosts=False)
    adapters = () if slots is None else write_q_proj_adapters(tmp_path, 3)
    cfg = replace(cfg, parameters=replace(
        cfg.parameters,
        lora=replace(cfg.parameters.lora, adapters=adapters, device_slots=slots or 0),
        tiered_moe_offload=replace(cfg.tiered_moe_offload, enabled=offload, extents_dir=extents),
    ))
    # Run the recipe's size and layout checks. Only the rank lookup and GPU allocations are replaced.
    dma_allocations = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: world_size)
    monkeypatch.setattr(pcie.AllReduce, "from_exchange_group", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(pcie.DcpAllToAll, "from_exchange_group", lambda **kw: object())
    monkeypatch.setattr(pcie, "DmaAllReduce", lambda **kw: dma_allocations.append(kw["max_bytes"]) or object())

    rt = qwen_bootstrap._collective_runtimes(cfg, None, None, coordinator=None, core_storage=None)
    prefill_bytes = tokens * cfg.geometry.hidden_size * 2
    assert dma_allocations == ([prefill_bytes] if expect_dma else [])
    assert (rt.prefill is not None) == expect_dma
    assert rt.collective.max_size >= prefill_bytes


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_tiered_lora_keeps_single_rank_and_roce_prefill(tmp_path, monkeypatch, world_size):
    cfg = _config(world_size=world_size, max_active=2, prefill_chunk=4096)
    lora = replace(cfg.parameters.lora, adapters=write_q_proj_adapters(tmp_path, 3), device_slots=2)
    cfg = replace(cfg, parameters=replace(cfg.parameters, lora=lora))
    channel = _FakeRoceRuntime(world_size)
    monkeypatch.setattr(qwen_bootstrap, "create_roce_runtime", lambda *args, **kwargs: channel)
    rt = qwen_bootstrap._collective_runtimes(
        cfg, None, None, coordinator=SimpleNamespace(spans_hosts=world_size > 1), core_storage=None,
    )
    assert rt.prefill is (channel if world_size > 1 else None)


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
