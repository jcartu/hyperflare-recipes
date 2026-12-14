# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for sharded model state, serial gathers and paged MLA drafts."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from b12x.comm.pcie.pcie_dcp_a2a import _SIGNAL_BYTES, _staging_layout
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.contract import CodecEncoding

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.analytical_rope import cos_sin, inverse_frequencies
from hyperflare_recipes.components.collectives import _restore_gather_rows, serial_gather_shape
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.config import replicated_attention_bytes
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as DEEPSEEK
from hyperflare_recipes.recipes.kimi3.config import DSAConfig, ModelConfig
from hyperflare_recipes.recipes.kimi3.contract import checkpoint_encoding
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards
from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.kimi31.dspark import accepted_slots, draft_attention_caps
from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI
from hyperflare_recipes.recipes.qwen38.attention import RotaryTables
from hyperflare_recipes.recipes.qwen38.dflash import draft_embedding
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.weights import embedding_extent


@pytest.mark.parametrize("world", [3, 4])
def test_attention_opt_out_charges_only_the_full_projections(world):
    checkpoint = DEEPSEEK.checkpoints[0]
    args = parse_args(["export", checkpoint.alias, "--row-shard-prefill", "--row-shard-attention",
                       "--no-zero-rep-attention"], recipes=recipes())
    context = ParameterContext(recipe=DEEPSEEK, checkpoint=checkpoint)
    replicated = DEEPSEEK.parameters.resolve(args, None, checkpoint.alias, context)
    sharded = replace(DEEPSEEK.parameters, row_shard_prefill=True, row_shard_attention=True)
    assert replicated_attention_bytes(world) == 0
    assert (DEEPSEEK.weights_bytes(checkpoint, world, replicated)
            - DEEPSEEK.weights_bytes(checkpoint, world, sharded)) == 20 * 124_780_800
    # The final TP3 group is padded. Only the eight live groups contribute.
    x = torch.arange(24, dtype=torch.float64).view(3, 8)
    weight = torch.arange(40, dtype=x.dtype).view(8, 5)
    partials = []
    for rank in range(world):
        first, last = TensorParallelShard(rank, world).padded_partition(8)
        partials.append(x[:, first:last] @ weight[first:last])
    assert torch.equal(sum(partials), x @ weight)


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_embedding_lookup_preserves_order_and_reuses_target_columns(geometry, world):
    table = torch.arange(9 * geometry.hidden_size).reshape(9, -1).remainder(197).bfloat16()
    ids = torch.tensor([8, 0, 4, 4, 1])
    columns = []
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        local = table[embedding_extent(shard, geometry)].contiguous()
        draft = draft_embedding(local, shard, hidden_size=geometry.hidden_size)
        assert draft is local and draft.nbytes * world == table.nbytes
        columns.append(draft[ids])
    assert torch.equal(torch.cat(columns, dim=-1), table[ids])


def test_analytical_angles_match_multimodal_tables_and_temporal_drafts():
    config = SimpleNamespace(head_dim=256, rope_parameters=dict(
        partial_rotary_factor=0.25, mrope_section=[11, 11, 10], rope_theta=10000000,
    ))
    tables = RotaryTables.allocate(config, 257, torch.device("cpu"))
    positions = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 82, 27], [256, 255, 254]])
    inverse = inverse_frequencies(64, 10000000, "cpu")
    actual = cos_sin(positions, inverse, axes=tables.axes)
    for got, expected in zip(actual, tables.gather(positions), strict=True):
        assert torch.equal(got, expected)
    draft = inverse_frequencies(128, 10000, "cpu")
    assert draft.nbytes == 256
    angles = positions[:, :1].clamp_min(0) * draft.repeat(2)
    cos, sin = cos_sin(positions, draft)
    assert torch.equal(cos, angles.cos().bfloat16())
    assert torch.equal(sin, angles.sin().bfloat16())


@pytest.mark.parametrize("world,shapes", [
    (3, ((32, 258816), (32, 129408))),
    (4, ((32, 258560), (32, 129280))),
    (4, ((32, 248320), (2048, 2560), (256, 256), (128, 1024))),
])
def test_serial_channel_has_one_counter_region_and_bounds_every_payload(world, shapes):
    def layout(rows, columns):
        return _staging_layout(signal_bytes=_SIGNAL_BYTES, world_size=world, max_batch_size=rows,
                               total_heads=columns // 64, head_dim=64)

    rows, columns = serial_gather_shape(*shapes)
    shared = layout(rows, columns)
    assert shared.slab_bytes < sum(layout(*shape).slab_bytes for shape in shapes)
    assert shared.signal_bytes <= shared.staging0_offset
    counters = shared.staging0_offset + shared.exchange_counter_offset
    assert shared.staging1_offset + shared.slot_bytes <= counters < shared.slab_bytes
    for count, width in shapes:
        assert width % columns == 0 and count * width <= shared.output_capacity_elems
        assert count * width * 2 <= shared.exchange_offset
    assert rows * columns == max(r * c for r, c in shapes)


@pytest.mark.parametrize("world,dtype,fragments", [(3, torch.float32, 2), (4, torch.bfloat16, 5)])
def test_fragmented_column_gather_preserves_bit_patterns(world, dtype, fragments):
    rows = 7
    local = [torch.arange(rows * fragments * 64, dtype=torch.int32).add(rank * 12345)
             .to(torch.int16).view(dtype).view(rows, -1) for rank in range(world)]
    transport = torch.cat([part.view(torch.bfloat16).view(-1, 64) for part in local], dim=1)
    expected = torch.cat(local, dim=1)
    restored = _restore_gather_rows(transport, torch.empty_like(expected), world)
    assert torch.equal(restored.view(torch.uint8), expected.view(torch.uint8))


def _serial_runtime(monkeypatch, world, rows, columns, gather_heads):
    """Plan the PCIe exchange on CPU and supply peer columns in memory."""
    layout = _staging_layout(signal_bytes=_SIGNAL_BYTES, world_size=world, max_batch_size=rows,
                             total_heads=columns // 64, head_dim=64)
    channel = SimpleNamespace(
        rank=0, world_size=world, device=torch.device("cpu"), exchange_group=range(world),
        max_batch_size=rows, total_heads=columns // 64, heads_per_rank=columns // (64 * world),
        head_dim=64, query_head_dim=64, _slot_bytes=layout.slot_bytes, _signal_ptrs=range(world),
        _exchange_chunks=layout.exchange_chunks, _exchange_offset=layout.exchange_offset,
        _exchange_counter_offset=layout.exchange_counter_offset, _owned_buffers=(SimpleNamespace(nbytes=layout.slab_bytes),),
        _threads_override=0, _block_limit_override=0, all_gather_heads=gather_heads,
        _resolve_launch_config=lambda *, threads, block_limit, **kw: (threads, block_limit),
    )
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", list)
    monkeypatch.setattr(collectives, "declare", lambda session, requests, **kw: session.extend(requests))
    return collectives.SerialGather(channel)


@pytest.mark.parametrize("dtype,columns,shared_width", [
    (torch.float32, 129280, 129280), (torch.bfloat16, 248320, 256),
])
def test_serial_gather_restores_logical_logits(monkeypatch, dtype, columns, shared_width):
    rows, world = 3, 4
    words = torch.arange(rows * columns * (dtype.itemsize // 2), dtype=torch.int32).to(torch.int16)
    expected = words.view(dtype).view(rows, columns)
    source, *peers = (part.contiguous() for part in expected.chunk(world, dim=1))
    transport_rows = words.numel() // shared_width

    def gather_heads(local_input, *, out, plan=None):
        assert local_input.shape == (transport_rows, shared_width // (64 * world), 64)
        torch.cat([local_input, *(peer.view(torch.bfloat16).view_as(local_input) for peer in peers)], dim=1, out=out)

    runtime = _serial_runtime(monkeypatch, world, transport_rows, shared_width, gather_heads)
    declared = torch.empty_like(expected)
    requests = []
    gather = collectives.PreparedAllGather(source, declared, runtime=runtime, session=requests,
                                           coordinator=None, name="logits")
    prepared = requests[0].prepare_call(SimpleNamespace(run=gather_heads))
    assert prepared.output.shape == (transport_rows, shared_width)
    assert prepared.output.dtype == torch.bfloat16
    prepared.run()
    for functional in (False, True):
        if functional:
            gather.functional(session=requests)
            assert gather.output_layout == (tuple(expected.shape), expected.stride(), dtype)
        for output in (None, torch.empty_like(expected)):
            result = gather(source, output=output)
            if output is not None:
                assert result is output
            elif not functional:
                assert result is declared
            assert result.shape == (rows, columns) and result.dtype == dtype
            assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))

    with pytest.raises(ValueError, match="fragmented"):
        collectives.ConcurrentAllGather(gather, workspace=None, session=requests, parallel_plans=())


def test_serial_sampling_broadcast_restores_rank_zero_fields(monkeypatch):
    from ignition.components.sampling import PreparedSampling
    from triton.runtime.interpreter import InterpretedFunction

    def interpret(kernel, args, grid, **options):
        return {grid: partial(InterpretedFunction(kernel.fn)[grid], **options)}

    monkeypatch.setattr("ignition.preparation.triton.warmup_triton", interpret)
    tokens = torch.arange(33, dtype=torch.int32)
    fields = (tokens, tokens % 3 == 0, tokens.float() - 2.5, tokens.float().view(-1, 1) / 64)
    sampler = PreparedSampling.__new__(PreparedSampling)
    sampler.sampled_tokens, sampler.sample_valid, sampler.maximum, sampler.probability_mass = (
        torch.zeros_like(field) for field in fields)

    def gather_heads(local_input, *, out, plan):
        first = root.send.view(torch.bfloat16).view_as(local_input)
        torch.cat((first, local_input), dim=1, out=out)

    runtime = _serial_runtime(monkeypatch, 2, 4, 128, gather_heads)
    root = collectives.PreparedBroadcast(tuple(field.clone() for field in fields), runtime=runtime,
                                          session=[], coordinator=None, name="root")
    root()
    broadcast = collectives.prepare_sampling_broadcast(sampler, runtime=runtime, session=[],
                                                       coordinator=None, name="sampling")
    assert broadcast.gather.fragment_width == 0
    assert broadcast.send.shape == (4, 2 * runtime.local_width)
    sampler.broadcast()
    for actual, expected in zip(sampler.broadcast_tensors, fields, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def _kimi_config(draft):
    full = (*range(4, 93, 4), 93)
    kda = dict(num_heads=96, kda_layers=[i for i in range(1, 94) if i not in full])
    return ModelConfig(dict(hidden_size=7168, num_hidden_layers=93, linear_attn_config=kda), {}, draft,
                       DSAConfig(32, 128, 2048, full))


@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("mode,dtype,size,codec", [
    (None, torch.float8_e4m3fn, 2_543_616, CodecEncoding.LATENT_576),
    ("bf16", torch.bfloat16, 2_912_256, CodecEncoding.BFLOAT16),
])
def test_draft_page_layout_and_native_mla_caps(world, mode, dtype, size, codec):
    model = resolve("kimi-k3.1-pro")
    flags = [] if mode is None else ["--draft-kv-dtype", mode]
    args = parse_args(["export", model.checkpoint.alias, *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    draft = DSparkConfig(dict(num_hidden_layers=5, num_attention_heads=96))
    if params.draft_kv_dtype is not None:
        draft = replace(draft, kv_dtype=params.draft_kv_dtype)
    config = _kimi_config(draft)
    ctx = ParameterContext(recipe=KIMI, checkpoint=model.checkpoint, world_size=world, root=params)
    costs = params.adjust_rank_costs(KIMI.costs(world, params.speculation), ctx)
    pool = ContinuationPool.for_model(config, world, 2, 3, "meta", speculative_tokens=7)
    assert costs.page_bytes == page_bytes(config) == size
    assert pool.layout.row_bytes == costs.state_row_bytes
    for layer in range(5):
        cache = pool.draft_attention(layer)
        assert cache.shape == (3, 128, 576) and cache.dtype == dtype
        caps = draft_attention_caps(cache, heads=96, tokens=7, page_width=2)
        assert caps.kv_dtype == dtype and caps.q_dtype == torch.bfloat16
        assert caps.max_cache_tokens == 256 and caps.num_cache_pages == 3
        name = f"draft{layer}.latent"
        partial = pool.layout.region(name)
        assert partial.nbytes == cache[0].nbytes
        assert checkpoint_encoding(name, partial.dtype, partial.shape) == codec
        assert checkpoint_encoding("cache." + name, torch.uint8, pool.pages[name].shape[1:]) == codec
    assert pool.attention(3).dtype == torch.float8_e4m3fn


def test_draft_slots_exclude_inactive_rejected_and_foreign_tokens():
    metadata = SimpleNamespace(starts=torch.tensor([255]), positions=torch.tensor([255, 256, 257, -1]),
                               requests=torch.zeros(4, dtype=torch.long),
                               token_page_table=torch.tensor([[2, 1]]).expand(4, -1))
    counts = torch.tensor([2])
    assert accepted_slots(metadata, counts, ContextShards.on(0, 2, "cpu")).tolist() == [-1, 128, -1, -1]
    assert accepted_slots(metadata, counts, ContextShards.on(1, 2, "cpu")).tolist() == [383, -1, -1, -1]
    with pytest.raises(ValueError, match="fp8 or bf16"):
        DSparkConfig({}, kv_dtype="fp16")
    for method in ("dspark", "dflash2"):
        params = replace(KIMI.parameters, speculation=replace(KIMI.speculation, method=method), draft_kv_dtype="bf16")
        with pytest.raises(UsageError, match="full-context MLA"):
            params.validate(ParameterContext(recipe=KIMI, checkpoint=KIMI.checkpoints[0]))
