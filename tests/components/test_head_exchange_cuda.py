# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Context-parallel head combination across hosts matches an exact log-sum-exp merge."""

import os

import pytest
import torch
import triton

from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay, traced_mutated_tensors

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
CUDA_GATE = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests",
)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("dim,pad", [(512, 0), (72, 4), (136, 4), (192, 4), (576, 4)])
def test_each_rank_merges_its_head_shard_from_every_ranks_partial(world, dim, pad):
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    torch.manual_seed(world)
    rows, heads = 5, 64
    local = heads // world
    width = pack_width(world, heads, dim)
    partials = [torch.randn(rows, heads + 1, dim + 2 * pad, device="cuda").bfloat16()[:, :heads, pad:pad + dim]
                if pad else torch.randn(rows, heads, dim, device="cuda").bfloat16() for _ in range(world)]
    lses = [(torch.randn(rows, heads + 2 * pad, device="cuda") * 4)[:, pad:pad + heads] for _ in range(world)]
    # Some ranks attended nothing for some heads, and one head nothing anywhere.
    lses[0][1, 3] = -float("inf")
    lses[-1][2, 5:9] = -float("inf")
    for lse in lses:
        lse[4, local + 1] = -float("inf")
        lse[4, 1] = -float("inf")
    sends = []
    for rank in range(world):
        backing = torch.full((rows, width + 2 * pad), -31, dtype=torch.bfloat16, device="cuda")
        send = backing[:, pad:pad + width]
        pack(partials[rank], lses[rank], send, torch.tensor([rank], device="cuda"), world)
        tail = send[:, (heads - local) * dim:].view(torch.float32)
        expected_lse = torch.cat((lses[rank][:, :rank * local], lses[rank][:, (rank + 1) * local:]), dim=1)
        assert torch.equal(tail, expected_lse)
        assert (backing[:, :pad] == -31).all() and (backing[:, pad + width:] == -31).all()
        sends.append(send)
    received = torch.empty((rows, world * width + 2 * pad), dtype=torch.bfloat16, device="cuda")
    gathered = received[:, pad:pad + world * width]
    gathered.copy_(torch.cat(sends, dim=1))
    stacked = torch.stack([p.float() for p in partials])
    total = torch.logsumexp(torch.stack(lses), dim=0)
    weights = torch.where(torch.isinf(total)[None], 0.0, torch.exp(torch.stack(lses) - total[None]))
    expected = (weights[..., None] * stacked).sum(0)
    for rank in range(world):
        backing = torch.full((rows, local, dim + 2 * pad), -31, dtype=torch.bfloat16, device="cuda")
        output = backing[:, :, pad:pad + dim]
        merge(gathered, partials[rank], lses[rank], output, torch.tensor([rank], device="cuda"), world)
        shard = expected[:, rank * local:(rank + 1) * local]
        torch.testing.assert_close(output.float(), shard, rtol=1e-2, atol=1e-2)
        assert not output.isnan().any()
        assert (backing[:, :, :pad] == -31).all() and (backing[:, :, pad + dim:] == -31).all()
        if rank in (0, 1):
            assert (output[4, 1] == 0).all()


@CUDA_GATE
def test_merge_propagates_nan_lse_and_zeroes_empty_heads():
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, heads, dim = 4, 16, 72
    partial = torch.ones((1, heads, dim), device="cuda", dtype=torch.bfloat16)
    lses = torch.zeros((world, 1, heads), device="cuda", dtype=torch.float32)
    lses[0, 0, 0] = lses[1, 0, 1] = float("nan")
    lses[:, 0, 2] = -float("inf")
    received = partial.new_empty((1, world * pack_width(world, heads, dim)))
    ranks = torch.arange(world, device="cuda")
    for rank, send in enumerate(received.chunk(world, dim=1)):
        pack(partial, lses[rank], send, ranks[rank], world)
    output = partial.new_full((1, heads // world, dim), -7)
    merge(received, partial, lses[0], output, ranks[0], world)
    assert output[0, :2].isnan().all()
    assert (output[0, 2] == 0).all()
    assert (output[0, 3] == 1).all()


@CUDA_GATE
@pytest.mark.parametrize(
    ("rows", "world", "heads", "dim"),
    [
        (16, 2, 16, 256),  # Mistral-5 Nano RoCE DCP
        (32, 4, 32, 256),  # Mistral-5 Flash RoCE DCP
        (16, 4, 64, 512),  # GLM-5.3 RoCE DCP
        (8, 4, 32, 72),
        (8, 4, 32, 136),
        (8, 4, 32, 576),
    ],
)
def test_head_exchange_evict_first_ptx_spills_and_cudagraph(rows, world, heads, dim):
    from hyperflare_recipes.components.head_exchange import _merge, _pack, merge, pack, pack_width

    device = torch.device("cuda")
    torch.manual_seed(rows + world + dim)
    local = heads // world
    pw = pack_width(world, heads, dim)
    partial = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    lse = torch.randn((rows, heads), dtype=torch.float32, device=device)
    received = torch.randn((rows, world * pw), dtype=torch.bfloat16, device=device)
    rank_t = torch.tensor([1 % world], dtype=torch.int64, device=device)

    send = torch.empty((rows, pw), dtype=torch.bfloat16, device=device)
    geometry = (world, local, dim, triton.next_power_of_2(dim))
    strides = (partial.stride(0), partial.stride(1), lse.stride(0))
    c_pack = _pack[(rows, world - 1, local)](
        partial, lse, send, rank_t, *strides, send.stride(0), *geometry,
    )
    out = torch.empty((rows, local, dim), dtype=torch.bfloat16, device=device)
    c_merge = _merge[(rows, local)](
        received, partial, lse, out, rank_t, received.stride(0), pw, *strides,
        out.stride(0), out.stride(1), *geometry,
    )
    torch.cuda.synchronize()
    assert c_pack.n_spills == 0
    assert c_merge.n_spills == 0
    assert any("ld.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert any("ld.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())

    eager_send = torch.empty_like(send)
    eager_out = torch.empty_like(out)
    pack(partial, lse, eager_send, rank_t, world)
    merge(received, partial, lse, eager_out, rank_t, world)
    pack(partial, lse, send, rank_t, world)
    merge(received, partial, lse, out, rank_t, world)
    torch.cuda.synchronize()

    def run():
        pack(partial, lse, send, rank_t, world)
        merge(received, partial, lse, out, rank_t, world)

    def reset():
        send.fill_(float("nan"))
        out.fill_(float("nan"))

    assert_cuda_graph_zero_alloc_replay(run, reset=reset)
    assert torch.equal(send.view(torch.uint8), eager_send.view(torch.uint8))
    assert torch.equal(out.view(torch.uint8), eager_out.view(torch.uint8))


@CUDA_GATE
@pytest.mark.parametrize("rank", [-1, 4, 999, 2**32])
def test_invalid_device_rank_leaves_destinations_and_guards_untouched(rank):
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, rows, heads, dim = 4, 3, 16, 136
    width = pack_width(world, heads, dim)
    partial = torch.ones((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    lse = torch.zeros((rows, heads), device="cuda", dtype=torch.float32)
    rank_t = torch.tensor([[rank]], device="cuda", dtype=torch.int64)
    received = partial.new_zeros((rows, world * width))
    send = partial.new_full((rows + 2, width + 16), -23)
    output = partial.new_full((rows + 2, heads // world, dim + 16), 17)
    pack(partial, lse, send[1:-1, 8:-8], rank_t, world)
    merge(received, partial, lse, output[1:-1, :, 8:-8], rank_t, world)
    torch.cuda.synchronize()
    assert (send == -23).all() and (output == 17).all()


@CUDA_GATE
def test_empty_exchange_does_not_write_staging_or_output():
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, heads, dim = 2, 8, 72
    width = pack_width(world, heads, dim)
    partial = torch.empty((0, heads, dim), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((0, heads), device="cuda", dtype=torch.float32)
    rank = torch.tensor(0, device="cuda", dtype=torch.int32)
    send = partial.new_full((1, width), -23)
    output = partial.new_full((1, heads // world, dim), 17)
    pack(partial, lse, send, rank, world)
    merge(partial.new_empty((0, world * width)), partial, lse, output[:0], rank, world)
    torch.cuda.synchronize()
    assert (send == -23).all() and (output == 17).all()


@CUDA_GATE
@pytest.mark.parametrize("padding", [0, 8])
def test_inductor_fullgraph_writes_both_pack_regions_in_place(padding):
    from torch._inductor.utils import run_and_get_code

    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, rows, heads, dim = 4, 3, 16, 136
    local = heads // world
    width = pack_width(world, heads, dim)
    torch.manual_seed(17)
    partial = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    lse = torch.randn((rows, heads), device="cuda", dtype=torch.float32)
    rank = torch.tensor([1], device="cuda", dtype=torch.int64)
    staging = partial.new_full((rows, width + padding), -31)
    send = staging[:, :width]
    output = partial.new_empty((rows, local, dim))
    received = partial.new_empty((rows, world * width))
    for source, peer in enumerate(received.chunk(world, 1)):
        pack(partial + source, lse - source, peer, rank.new_tensor([source]), world)

    def run(partial, lse, send, received, output, rank):
        pack(partial, lse, send, rank, world)
        merge(received, partial, lse, output, rank, world)
        return send, output

    def reset():
        send.fill_(float("nan"))
        output.fill_(float("nan"))

    expected_send, expected_output = run(partial, lse, torch.empty_like(send), received, torch.empty_like(output), rank)
    expected_tail = torch.cat((lse[:, :local], lse[:, 2 * local:]), dim=1)
    pointers = send.data_ptr(), output.data_ptr()
    args = (partial, lse, send, received, output, rank)
    assert traced_mutated_tensors(lambda: run(*args)) == [{"Send"}, {"Output"}]
    compiled = torch.compile(run, backend="inductor", fullgraph=True, dynamic=False)
    reset()
    (sent, merged), code = run_and_get_code(compiled, *args)
    assert (sent.data_ptr(), merged.data_ptr()) == pointers
    assert sent.stride() == (width + padding, 1)
    assert code and not any(op in text for text in code for op in (
        "empty_strided_cuda(", "aten.clone.", "clone_preserve_strides(", "aten.copy_.", ".copy_(", "triton_poi_fused_",
    ))

    def check_buffers():
        assert (send.data_ptr(), output.data_ptr()) == pointers
        assert torch.equal(send.view(torch.uint8), expected_send.view(torch.uint8))
        assert (staging[:, width:] == -31).all()
        assert torch.equal(send[:, (heads - local) * dim:].view(torch.float32), expected_tail)
        assert torch.equal(output.view(torch.uint8), expected_output.view(torch.uint8))

    check_buffers()
    reset()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    compiled(*args)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    check_buffers()
    assert_cuda_graph_zero_alloc_replay(lambda: compiled(*args), reset=reset)
    check_buffers()
