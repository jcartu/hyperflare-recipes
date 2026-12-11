# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared schedule lifetimes across compiled attention and numerical scratch reuse."""

import copy
import os

import pytest
import torch

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_schedule import PreparedPagedSchedules
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU"
)


@torch.no_grad()
def test_compiled_schedule_groups_survive_mutable_inputs_and_scratch_reuse():
    device = torch.device("cuda:0")
    torch.manual_seed(637)
    batch, width, rows, page, context = 3, 6, 18, 128, 4099
    physical = (context + page - 1) // page
    key = (
        torch.randn(1 + batch * physical, page, 1, 128, device=device) * 0.2
    ).bfloat16()
    value = torch.randn_like(key) * 0.2
    table = torch.zeros((batch, 64), dtype=torch.int32, device=device)
    for request in range(batch):
        table[request, :physical] = torch.arange(
            1 + request * physical, 1 + (request + 1) * physical, device=device
        )
    lengths = torch.full((batch,), context, dtype=torch.int32, device=device)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * width
    selected = torch.full((1, rows, 16), -1, dtype=torch.int32, device=device)
    key64, value64 = key.view(-1, 64, 1, 128), value.view(-1, 64, 1, 128)
    table64 = torch.zeros((batch, 128), dtype=torch.int32, device=device)
    for request in range(batch):
        table64[request, : physical * 2] = torch.arange(
            2 + request * physical * 2, 2 + (request + 1) * physical * 2, device=device
        )
    queries = [
        (torch.randn(rows, 16, 128, device=device) * 0.2).bfloat16() for _ in range(3)
    ]
    outputs = [torch.empty_like(q) for q in queries]
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="shared-paged-schedules",
        workload_schema="shared-paged-schedules",
        numerical_policy="default",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        schedules = PreparedPagedSchedules(
            lengths, cu, len(queries)
        )
        operations = [
            PreparedPagedAttention(
                q,
                key if index < 2 else key64,
                value if index < 2 else value64,
                table if index < 2 else table64,
                lengths,
                cu,
                output,
                selected_blocks=selected,
                mode="verify",
                width=width,
                session=session,
                workspace=arena,
                name=f"attention{index}",
                schedules=schedules,
            )
            for index, (q, output) in enumerate(zip(queries, outputs, strict=True))
        ]
        schedules.finalize(session)
        session.tune()
        keys = [schedule.key for schedule in schedules.groups]
        assert keys[0] != keys[2]
        assert [operation.schedule_slot for operation in operations] == [
            keys.index(key) for key in keys
        ]
        assert (
            schedules.storage.untyped_storage().data_ptr()
            != arena.tensor.untyped_storage().data_ptr()
        )

        def forward():
            schedules()
            for operation in operations:
                arena.tensor.fill_(197)
                operation()

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        for turn, counts in enumerate(([6, 6, 6], [1, 0, 3], [0, 0, 0], [6, 2, 6])):
            caches = [context - turn * 127 if count else 0 for count in counts]
            lengths.copy_(torch.tensor(caches, dtype=torch.int32, device=device))
            boundaries = [0]
            for count in counts:
                boundaries.append(boundaries[-1] + count)
            cu.copy_(torch.tensor(boundaries, dtype=torch.int32, device=device))
            selected.fill_(-1)
            expected = [torch.empty_like(output) for output in outputs]
            for request, count in enumerate(counts):
                for local in range(count):
                    row = boundaries[request] + local
                    position = caches[request] - count + local
                    blocks = [0, 1, position // page]
                    selected[0, row, :3] = torch.tensor(
                        blocks, dtype=torch.int32, device=device
                    )
                    tokens = (
                        torch.tensor(blocks, device=device)[:, None] * page
                        + torch.arange(page, device=device)
                    ).flatten()
                    tokens = tokens[tokens <= position]
                    pages = table[request, tokens // page].long()
                    k, v = (
                        key[pages, tokens % page, 0].float(),
                        value[pages, tokens % page, 0].float(),
                    )
                    for q, result in zip(queries, expected, strict=True):
                        scores = q[row].float() @ k.T / (128**0.5)
                        result[row] = (scores.softmax(-1) @ v).bfloat16()
            schedules.storage.fill_(197)
            for output in outputs:
                output.fill_(float("nan"))
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            for output, reference in zip(outputs, expected, strict=True):
                torch.testing.assert_close(
                    output[: boundaries[-1]],
                    reference[: boundaries[-1]],
                    rtol=0.025,
                    atol=0.0003,
                )
                if boundaries[-1] == 0:
                    assert torch.isnan(output).all()
        graph.reset()


@torch.no_grad()
@pytest.mark.parametrize("shared", [False, True], ids=["independent", "shared"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "populated"])
def test_ordered_verification_and_prefill_graphs_rebuild_aliased_schedules(
    shared, empty
):
    device = torch.device("cuda:0")
    context = 4099
    torch.manual_seed(639)
    key = (torch.randn(34, 128, 1, 128, device=device) * 0.2).to(torch.float8_e4m3fn)
    value = (torch.randn_like(key.float()) * 0.2).to(key.dtype)
    table = torch.arange(1, 34, dtype=torch.int32, device=device)[None].contiguous()
    arena = ScratchArena(device, overlap=False)
    variants = []
    with RecordedPreparationSession(
        device=device,
        checkpoint="ordered-paged-schedules",
        workload_schema="ordered-paged-schedules",
        numerical_policy="default",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        for mode, rows in (("extend", 4096), ("extend", 33), ("verify", 6)):
            lengths = torch.tensor([context], dtype=torch.int32, device=device)
            cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
            selected = torch.full((1, rows, 16), -1, dtype=torch.int32, device=device)
            if not empty:
                last = (torch.arange(rows, device=device) + context - rows) // 128
                selected[0, :, 0] = 0
                selected[0, :, 1] = torch.where(last >= 1, 1, -1)
                selected[0, :, 2] = torch.where(last >= 2, last, -1)
            query = (torch.randn(rows, 16, 128, device=device) * 0.2).bfloat16()
            output = torch.empty_like(query)
            schedules = PreparedPagedSchedules(lengths, cu, 1)
            operation = PreparedPagedAttention(
                query,
                key,
                value,
                table,
                lengths,
                cu,
                output,
                selected_blocks=selected,
                mode=mode,
                width=rows if mode == "verify" else 1,
                session=session,
                workspace=arena,
                name=f"attention.{mode}{rows}",
                schedules=schedules,
            )
            schedules.finalize(session)
            variants.append((operation, schedules, lengths, cu, selected))
        schedule_backing = torch.zeros(max(item[1].storage.numel() for item in variants),
                                       dtype=torch.uint8, device=device)
        for operation, schedules, *_ in variants:
            schedules.storage = schedule_backing[:schedules.storage.numel()].view_as(schedules.storage)
            operation.schedule_storage = schedules.storage
        session.tune()
        from b12x.preparation.types import require_prepared

        assert (
            len({item[1].storage.untyped_storage().data_ptr() for item in variants})
            == 1
        )
        for operation, *_ in variants[:2]:
            scratch_plan = require_prepared(operation.plan, "attention.gqa").scratch_plan
            assert scratch_plan.caps.mode == "extend"
            assert scratch_plan.caps.max_partial_rows == 0
            assert scratch_plan.plan.split_kv is False
            assert operation.schedule_slot == -1
        verify_scratch = require_prepared(variants[-1][0].plan, "attention.gqa").scratch_plan
        assert verify_scratch.caps.mode == "verify"
        assert verify_scratch.caps.max_partial_rows >= 6 * 32
        assert verify_scratch.plan.split_kv is True
        assert variants[-1][0].schedule_slot == 0
        compiled, graphs, controls = [], [], []
        for operation, schedules, *_ in variants:
            if not shared:
                operation.schedule_slot = -1

            def forward(operation=operation, schedules=schedules):
                if shared:
                    schedules()
                operation()

            arena.tensor.fill_(0x55)
            compiled.append(compile_forward(forward))
            try:
                torch.cuda.synchronize()
            except RuntimeError as error:
                error.add_note(
                    f"attention rows={operation.arguments['q'].shape[0]}, shared={shared}, "
                    f"empty={empty}, schedule_slot={operation.schedule_slot}"
                )
                raise
            if empty:
                assert not operation.arguments["output"].count_nonzero()
            control = copy.copy(operation)
            control.schedule_slot = -1
            control.arguments = dict(
                operation.arguments,
                output=torch.empty_like(operation.arguments["output"]),
            )
            controls.append(control)
        for forward in compiled:
            forward()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                forward()
            graphs.append(graph)
        session.freeze()
        for index, count in ((0, 4096), (2, 0), (1, 33), (0, 17), (2, 6), (0, 4096)):
            operation, schedules, lengths, cu, selected = variants[index]
            lengths.fill_(context if count else 0)
            cu.copy_(torch.tensor([0, count], dtype=torch.int32, device=device))
            positions = torch.arange(selected.shape[1], device=device) + context - count
            last = positions // 128
            live = torch.arange(selected.shape[1], device=device) < count
            selected.fill_(-1)
            selected[0, :, 0] = torch.where(live, 0, -1)
            selected[0, :, 1] = torch.where(live & (last >= 1), 1, -1)
            selected[0, :, 2] = torch.where(live & (last >= 2), last, -1)
            schedules.storage.fill_(197)
            operation.arguments["output"].fill_(float("nan"))
            controls[index].arguments["output"].fill_(float("nan"))
            arena.tensor.fill_(0x55)
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graphs[index].replay()
            torch.cuda.synchronize()
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            arena.tensor.fill_(0x55)
            controls[index]()
            torch.testing.assert_close(
                operation.arguments["output"],
                controls[index].arguments["output"],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        for graph in graphs:
            graph.reset()


@torch.no_grad()
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
@pytest.mark.parametrize("shared_schedules", [True, False], ids=["shared", "independent"])
def test_prefill_split_kv_graph_replay_with_and_without_shared_schedules(
    kv_dtype, shared_schedules
):
    device = torch.device("cuda:0")
    torch.manual_seed(918)
    page, hq, hkv, dim = 128, 16, 2, 128
    q_cap = 256
    context = 4099
    physical = (context + page - 1) // page
    raw_k = (torch.randn(1 + physical, page, hkv, dim, device=device) * 0.25).bfloat16()
    raw_v = (torch.randn(1 + physical, page, hkv, dim, device=device) * 0.25).bfloat16()
    if kv_dtype == torch.float8_e4m3fn:
        k_descale = torch.tensor([0.75], dtype=torch.float32, device=device)
        v_descale = torch.tensor([1.25], dtype=torch.float32, device=device)
        key = (raw_k.float() / k_descale).to(kv_dtype)
        value = (raw_v.float() / v_descale).to(kv_dtype)
        ref_k = key.float() * k_descale
        ref_v = value.float() * v_descale
    else:
        k_descale = v_descale = None
        key, value = raw_k, raw_v
        ref_k, ref_v = key.float(), value.float()
    table = torch.arange(1, 1 + physical, dtype=torch.int32, device=device)[None].contiguous()
    lengths = torch.tensor([context], dtype=torch.int32, device=device)
    cu = torch.tensor([0, q_cap], dtype=torch.int32, device=device)
    queries = [
        (torch.randn(q_cap, hq, dim, device=device) * 0.25).bfloat16() for _ in range(2)
    ]
    outputs = [torch.empty_like(q) for q in queries]
    arena = ScratchArena(device, overlap=False)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"prefill-split-kv-{kv_dtype}-{shared_schedules}",
        workload_schema="prefill-split-kv-schedules",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        schedules = PreparedPagedSchedules(lengths, cu, len(queries)) if shared_schedules else None
        operations = [
            PreparedPagedAttention(
                q,
                key,
                value,
                table,
                lengths,
                cu,
                output,
                k_descale=k_descale,
                v_descale=v_descale,
                mode="prefill",
                width=1,
                session=session,
                workspace=arena,
                name=f"prefill_attn{idx}",
                schedules=schedules,
            )
            for idx, (q, output) in enumerate(zip(queries, outputs, strict=True))
        ]
        if schedules is not None:
            schedules.finalize(session)
        session.tune()

        from b12x.preparation.types import require_prepared

        if schedules is not None:
            assert [op.schedule_slot for op in operations] == [0, 0]
            assert len({schedule.key for schedule in schedules.groups}) == 1
        for op in operations:
            scratch_plan = require_prepared(op.plan, "attention.gqa").scratch_plan
            assert scratch_plan.caps.mode == "extend"
            assert scratch_plan.caps.max_partial_rows > 0
            assert scratch_plan.plan.split_kv is True

        def forward():
            if schedules is not None:
                schedules()
            for op in operations:
                arena.tensor.fill_(0xA5)
                op()

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        repeat = hq // hkv
        for live_q, live_ctx in ((29, context), (128, context - 257), (0, 0), (256, context)):
            lengths.fill_(live_ctx)
            cu.copy_(torch.tensor([0, live_q], dtype=torch.int32, device=device))
            if schedules is not None:
                schedules.storage.fill_(0xC3)
            for out in outputs:
                out.fill_(float("nan"))
            torch.cuda.synchronize()
            allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocs
            if live_q == 0:
                for out in outputs:
                    assert torch.isnan(out).all()
                continue
            pos = torch.arange(live_ctx, device=device)
            pids = table[0, pos // page].long()
            k_seq = ref_k[pids, pos % page].repeat_interleave(repeat, dim=1)
            v_seq = ref_v[pids, pos % page].repeat_interleave(repeat, dim=1)
            q_pos = torch.arange(live_ctx - live_q, live_ctx, device=device)[:, None]
            causal_mask = pos[None, :] > q_pos
            for q, out in zip(queries, outputs, strict=True):
                assert torch.isnan(out[live_q:]).all()
                scores = torch.einsum("qhd,khd->qhk", q[:live_q].float(), k_seq) / (dim**0.5)
                scores = scores.masked_fill(causal_mask[:, None, :], float("-inf"))
                ref = torch.einsum("qhk,khd->qhd", scores.softmax(-1), v_seq)
                obs = out[:live_q].float()
                assert torch.isfinite(obs).all()
                rel_err = (obs - ref).norm() / ref.norm().clamp_min(1e-6)
                cos = torch.nn.functional.cosine_similarity(
                    obs.flatten(), ref.flatten(), dim=0
                )
                if kv_dtype == torch.float8_e4m3fn:
                    assert cos.item() > 0.999, f"fp8 q={live_q} cos={cos.item()}"
                    assert rel_err.item() < 0.04, f"fp8 q={live_q} rel={rel_err.item()}"
                else:
                    assert cos.item() > 0.9998, f"bf16 q={live_q} cos={cos.item()}"
                    assert rel_err.item() < 0.01, f"bf16 q={live_q} rel={rel_err.item()}"
        graph.reset()
