# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared pure-CuTeDSL IsoCast v3 page-local attention for Ergo and Inkling 2.

Unlike upstream 512-token PCA bisection, each 128-token page uses four contiguous
32-token cells, a Page-0 key-only gauge and a page-local ``v_ref``.

Bridges Flare's 128-token Helios page tables (``PagedStateStorage`` with 4 IsoCast cells
per 128-token page = 19,232 B/page/KV-head at D=128, 3.41x smaller than BF16 and 41.3%
smaller than FP8) with ``b12x.attention.isocast`` (pure-CuTeDSL SM120/SM121 engine by
Antonio Fiumano / repne_00603_12051, https://github.com/repne/isocast, Apache-2.0).

Key invariants:
- One-shot 128-token Helios page ownership: each 128-token page ``p`` is packed exactly once
  when token ``(p + 1) * 128 - 1`` is committed, writing only to ``page_table[req, p]`` and
  never mutating any earlier completed page.
- Zero host synchronizations (no ``.item()``, ``.cpu()``, or ``.tolist()``) across decode,
  prefill, speculative verify, and speculative commit, making every mode 100% CUDAGraph-safe.
- Exact local window (``local_window=128`` on Ergo, ``local_window=1024`` on Inkling 2)
  evaluated in FP32/BF16 with Inkling 2 exact relative bias for ``dist < 1024``, merged with
  far pure-CuTeDSL IsoCast pages (``dist >= local_window``) via ``merge_attention_lse``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from b12x.attention import isocast as b12x_isocast

PAGE_TOKENS = 128
ERGO_LOCAL_WINDOW = 128
ERGO_EXACT_TAIL_TOKENS = ERGO_LOCAL_WINDOW + PAGE_TOKENS  # 256

INKLING2_LOCAL_WINDOW = 1024
INKLING2_EXACT_TAIL_TOKENS = INKLING2_LOCAL_WINDOW + PAGE_TOKENS  # 1152

_FAR_CHUNK_TOKENS = 16


@triton.jit
def _expand_ragged_metadata_kernel(
    Starts,
    Lengths,
    QueryStartLoc,
    Counts,
    OutReqIds,
    OutPositions,
    OutAcceptMask,
    B: tl.constexpr,
    T_MAX: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    """Map packed token index t in [0, T_MAX) to (req_id, abs_pos, accept_mask) on GPU."""
    t = tl.program_id(0)
    if t >= T_MAX:
        return
    found_req = -1
    found_pos = -1
    found_acc = 0
    for b in range(0, B):
        q0 = tl.load(QueryStartLoc + b).to(tl.int32)
        ln = tl.load(Lengths + b).to(tl.int32)
        in_req = (ln > 0) & (t >= q0) & (t < q0 + ln)
        if in_req:
            offset = t - q0
            st = tl.load(Starts + b).to(tl.int32)
            found_req = b
            found_pos = st + offset
            if HAS_COUNTS:
                cnt = tl.load(Counts + b).to(tl.int32)
                found_acc = tl.where(offset < cnt, 1, 0)
            else:
                found_acc = 1
    tl.store(OutReqIds + t, found_req.to(tl.int32))
    tl.store(OutPositions + t, found_pos.to(tl.int32))
    tl.store(OutAcceptMask + t, found_acc.to(tl.int32))


@triton.jit
def _causal_local_attention_kernel(
    Q,
    KNew,
    VNew,
    KRing,
    VRing,
    Positions,
    ReqIds,
    StateRows,
    Starts,
    QueryStartLoc,
    FarEndPos,
    RelLogits,
    OutLoc,
    OutLse,
    q_scale,
    ring_cap,
    ring_row_stride,
    rel_extent,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    HAS_REL: tl.constexpr,
):
    """Exact causal local-window attention over [FarEndPos[t] .. Positions[t]] with optional relative bias.

    Grid: ``(T_max, H_q)``. Zero host sync, zero intermediate [T, cap, D] HBM allocation.
    Supports strided continuation rows via ``ring_row_stride`` (in BF16 elements).
    """
    t = tl.program_id(0).to(tl.int64)
    hq = tl.program_id(1).to(tl.int64)
    hkv = hq // G
    d_offs = tl.arange(0, D)

    req = tl.load(ReqIds + t).to(tl.int64)
    pos = tl.load(Positions + t).to(tl.int64)
    if (req < 0) | (pos < 0):
        out_base = (t * H_Q + hq) * D
        tl.store(OutLoc + out_base + d_offs, tl.zeros((D,), dtype=tl.bfloat16))
        tl.store(OutLse + t * H_Q + hq, float("-inf"))
        return

    row = tl.load(StateRows + req).to(tl.int64)
    req_start = tl.load(Starts + req).to(tl.int64)
    q0 = tl.load(QueryStartLoc + req).to(tl.int64)
    far_end = tl.load(FarEndPos + t).to(tl.int64)

    q_base = (t * H_Q + hq) * D
    q_vec = tl.load(Q + q_base + d_offs).to(tl.float32) * q_scale

    ring_base_elems = row * ring_row_stride.to(tl.int64) + hkv * ring_cap * D
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    kp = far_end
    while kp <= pos:
        if kp >= req_start:
            src_t = q0 + (kp - req_start)
            kv_base = (src_t * H_KV + hkv) * D
            k_vec = tl.load(KNew + kv_base + d_offs).to(tl.float32)
            v_vec = tl.load(VNew + kv_base + d_offs).to(tl.float32)
        else:
            slot = kp % ring_cap
            kv_base = ring_base_elems + slot * D
            k_vec = tl.load(KRing + kv_base + d_offs).to(tl.float32)
            v_vec = tl.load(VRing + kv_base + d_offs).to(tl.float32)

        score = tl.sum(q_vec * k_vec, axis=0)
        if HAS_REL:
            dist = pos - kp
            in_rel = (dist >= 0) & (dist < rel_extent)
            rel_idx = tl.where(in_rel, dist, 0)
            rel_val = tl.load(RelLogits + (t * H_Q + hq) * rel_extent + rel_idx).to(tl.float32)
            score = score + tl.where(in_rel, rel_val, 0.0)

        m_new = tl.maximum(m_i, score)
        alpha = tl.exp(m_i - m_new)
        p_w = tl.exp(score - m_new)
        l_i = l_i * alpha + p_w
        acc = acc * alpha + p_w * v_vec
        m_i = m_new
        kp += 1

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_vec = (acc * inv_l).to(tl.bfloat16)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1.0e-38)), float("-inf"))
    out_base = (t * H_Q + hq) * D
    tl.store(OutLoc + out_base + d_offs, out_vec)
    tl.store(OutLse + t * H_Q + hq, lse_val)


def _expand_metadata_gpu(
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    t_max: int,
    counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync GPU expansion of ragged batch metadata into per-token arrays."""
    dev = starts.device
    b = int(starts.shape[0])
    req_ids = torch.empty((t_max,), device=dev, dtype=torch.int32)
    positions = torch.empty((t_max,), device=dev, dtype=torch.int32)
    accept_mask = torch.empty((t_max,), device=dev, dtype=torch.int32)
    if t_max == 0:
        return req_ids, positions, accept_mask
    dummy_counts = counts.to(torch.int32).contiguous() if counts is not None else lengths.to(torch.int32).contiguous()
    _expand_ragged_metadata_kernel[(t_max,)](
        starts.to(torch.int32).contiguous(),
        lengths.to(torch.int32).contiguous(),
        query_start_loc.to(torch.int32).contiguous(),
        dummy_counts,
        req_ids,
        positions,
        accept_mask,
        B=b,
        T_MAX=t_max,
        HAS_COUNTS=(counts is not None),
        num_warps=1,
    )
    return req_ids, positions, accept_mask


def _run_isocast_attention_cpu_fallback(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_raw_state: torch.Tensor,
    v_raw_state: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    q_scale: float,
    is_verify: bool,
    relative_logits: Optional[torch.Tensor],
    sink: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
) -> None:
    """CPU reference path for non-CUDA unit tests."""
    out.zero_()
    b, h_q, d = int(state_rows.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv = int(k.shape[1])
    ring_cap = int(k_raw_state.shape[2])
    g = h_q // h_kv
    for bi in range(b):
        ln = int(lengths[bi].item())
        if ln <= 0:
            continue
        row = int(state_rows[bi].item())
        st = int(starts[bi].item())
        q0 = int(query_start_loc[bi].item())
        q1 = q0 + ln
        # Build history from ring + current chunk
        hist_len = min(st, ring_cap)
        if hist_len > 0:
            idx = (torch.arange(st - hist_len, st, dtype=torch.long) % ring_cap)
            k_hist = k_raw_state[row, :, idx, :]
            v_hist = v_raw_state[row, :, idx, :]
            k_cat = torch.cat([k_hist, k[q0:q1].permute(1, 0, 2)], dim=1)
            v_cat = torch.cat([v_hist, v[q0:q1].permute(1, 0, 2)], dim=1)
            k_pos = torch.arange(st - hist_len, st + ln, dtype=torch.long)
        else:
            k_cat = k[q0:q1].permute(1, 0, 2)
            v_cat = v[q0:q1].permute(1, 0, 2)
            k_pos = torch.arange(st, st + ln, dtype=torch.long)
        q_pos = torch.arange(st, st + ln, dtype=torch.long)
        qf = q[q0:q1].float().view(ln, h_kv, g, d).permute(1, 2, 0, 3)
        scores = torch.matmul(qf, k_cat.float().unsqueeze(1).transpose(-1, -2)).reshape(h_q, ln, -1) * float(q_scale)
        dist = q_pos[:, None] - k_pos[None, :]
        causal = dist >= 0
        if relative_logits is not None:
            re = int(relative_logits.shape[-1])
            in_rel = causal & (dist < re)
            rel_t = relative_logits[q0:q1].float().permute(1, 0, 2)
            scores = scores + torch.where(in_rel.unsqueeze(0), rel_t.gather(2, dist.clamp(0, re - 1).unsqueeze(0).expand(h_q, ln, -1)), 0.0)
        scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1).permute(1, 0)
        probs = torch.softmax(scores, dim=-1).view(h_kv, g, ln, -1)
        res = torch.matmul(probs, v_cat.float().unsqueeze(1)).reshape(h_q, ln, d).permute(1, 0, 2)
        if sink is not None:
            res = res * torch.sigmoid(lse - sink[q0:q1].float()).unsqueeze(-1)
        if gate is not None:
            res = res * torch.sigmoid(gate[q0:q1].float())
        out[q0:q1].copy_(res.to(out.dtype))
        if not is_verify:
            keep = min(ln, ring_cap)
            src_k = k[q1 - keep : q1].permute(1, 0, 2)
            src_v = v[q1 - keep : q1].permute(1, 0, 2)
            dst_idx = (torch.arange(st + ln - keep, st + ln, dtype=torch.long) % ring_cap)
            k_raw_state[row, :, dst_idx, :] = src_k
            v_raw_state[row, :, dst_idx, :] = src_v


@torch.library.custom_op(
    "hyperflare_isocast::global_attention",
    mutates_args=(
        "plane_p1",
        "cell_stats",
        "plane_mo",
        "plane_v",
        "s_V",
        "plane_k_lsb",
        "k_raw_state",
        "v_raw_state",
        "lam_d_state",
        "signs_q_state",
        "signs_k_state",
        "out",
    ),
)
def _isocast_global_attention_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    k_raw_state: torch.Tensor,
    v_raw_state: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    page_table: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    signs: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    kappa_t2: float,
    mono_alpha: float,
    mono_eps_mult: float,
    stride_m: int,
    q_scale: float,
    local_window: int,
    max_far_cells: int,
    is_verify: bool,
    relative_logits: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> None:
    t_max, h_q, d = (int(x) for x in q.shape)
    h_kv = int(k.shape[1])
    if t_max == 0:
        return
    # Cover the full table before writing any pages. Shape metadata is capture-safe.
    max_c_cap = int(page_table.shape[1]) * int(plane_p1.shape[2])
    if max_far_cells < max_c_cap:
        raise ValueError(
            f"max_far_cells={max_far_cells} cannot cover the page table ({max_c_cap} cells required)"
        )
    if q.device.type != "cuda":
        _run_isocast_attention_cpu_fallback(
            q=q, k=k, v=v, k_raw_state=k_raw_state, v_raw_state=v_raw_state,
            state_rows=state_rows, starts=starts, lengths=lengths,
            query_start_loc=query_start_loc, out=out, q_scale=float(q_scale),
            is_verify=bool(is_verify), relative_logits=relative_logits, sink=sink, gate=gate,
        )
        return

    pool = b12x_isocast.pool_from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )
    cfg = b12x_isocast.IsoCastConfig(
        eps=float(eps),
        kappa_t2=float(kappa_t2),
        mono_alpha=float(mono_alpha),
        mono_eps_mult=float(mono_eps_mult),
        sink_tokens=0,
        local_tokens=int(local_window),
        stride_m=int(stride_m),
    )

    # 1. Zero-sync GPU expansion of ragged batch metadata into per-token arrays
    req_ids, positions, accept_mask = _expand_metadata_gpu(starts, lengths, query_start_loc, t_max)
    end_positions = (starts.to(torch.int32) + lengths.to(torch.int32)).contiguous()

    # 2. Pack any newly completed 128-token Helios pages once BEFORE attention (without mutating k_raw_state yet,
    #    so prefill chunks larger than ring_cap can still read untouched prior ring tokens during local attention).
    if not is_verify:
        b12x_isocast.commit_and_pack_pages_128(
            k_new=k,
            v_new=v,
            k_raw_ring=k_raw_state,
            v_raw_ring=v_raw_state,
            lam_d_state=lam_d_state,
            signs_q_state=signs_q_state,
            signs_k_state=signs_k_state,
            pool=pool,
            page_table=page_table,
            positions=positions,
            req_ids=req_ids,
            accept_mask=accept_mask,
            state_rows=state_rows,
            starts=starts,
            query_start_loc=query_start_loc,
            end_positions=end_positions,
            signs=signs,
            stride_m=int(stride_m),
            d_rot=0,
            pack_pages=True,
            append_ring=False,
        )

    # 3. Exact causal local attention over [far_end_pos[t] .. positions[t]] (zero host sync)
    active = (req_ids >= 0) & (positions >= 0)
    far_pages = torch.where(
        active,
        ((positions + 1 - int(local_window)).clamp_min(0) // PAGE_TOKENS),
        torch.zeros_like(positions),
    ).to(torch.int32)
    far_end_pos = (far_pages * PAGE_TOKENS).to(torch.int32).contiguous()

    loc_out = torch.empty((t_max, h_q, d), device=q.device, dtype=torch.bfloat16)
    loc_lse = torch.empty((t_max, h_q), device=q.device, dtype=torch.float32)
    has_rel = relative_logits is not None
    rel_extent = int(relative_logits.shape[-1]) if has_rel else 1
    rel_buf = relative_logits.contiguous() if has_rel else q
    _causal_local_attention_kernel[(t_max, h_q)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        k_raw_state,
        v_raw_state,
        positions,
        req_ids,
        state_rows.to(torch.int32).contiguous(),
        starts.to(torch.int32).contiguous(),
        query_start_loc.to(torch.int32).contiguous(),
        far_end_pos,
        rel_buf,
        loc_out,
        loc_lse,
        float(q_scale),
        int(k_raw_state.shape[2]),
        int(k_raw_state.stride(0)),
        rel_extent,
        H_Q=h_q,
        H_KV=h_kv,
        G=h_q // h_kv,
        D=d,
        HAS_REL=has_rel,
        num_warps=4,
    )

    # 4. Far packed pages via pure-CuTeDSL IsoCast paged_decode (zero host sync, static chunk loop)
    pt_i32 = page_table.to(torch.int32).contiguous()
    rows_i32 = state_rows.to(torch.int32).contiguous()

    far_out = torch.empty((t_max, h_q, d), device=q.device, dtype=torch.bfloat16)
    far_lse = torch.empty((t_max, h_q), device=q.device, dtype=torch.float32)
    chunk = min(t_max, _FAR_CHUNK_TOKENS)
    for s0 in range(0, t_max, chunk):
        s1 = min(t_max, s0 + chunk)
        tc = s1 - s0
        req_safe = req_ids[s0:s1].clamp_min(0).to(torch.long)
        rows_safe = rows_i32.index_select(0, req_safe).clamp_min(0).to(torch.long)
        pt_sl = pt_i32.index_select(0, req_safe).contiguous()
        sq_sl = signs_q_state.index_select(0, rows_safe).contiguous()
        sk_sl = signs_k_state.index_select(0, rows_safe).contiguous()
        nc_sl = far_pages[s0:s1] * pool.page_cells

        empty_ex = torch.empty((tc, h_kv, 0, d), device=q.device, dtype=torch.bfloat16)
        zero_tex = torch.zeros((tc,), device=q.device, dtype=torch.int32)
        fo_4d = torch.empty((tc, 1, h_q, d), device=q.device, dtype=torch.bfloat16)
        fl_2d = torch.empty((tc, h_q), device=q.device, dtype=torch.float32)
        b12x_isocast.paged_decode(
            q_raw=q[s0:s1].view(tc, h_q, 1, d).contiguous(),
            k_ex=empty_ex,
            v_ex=empty_ex,
            pool=pool,
            page_table=pt_sl,
            num_cells_per_req=nc_sl,
            max_cells=max_c_cap,
            signs=signs,
            config=cfg,
            signs_q=sq_sl,
            signs_k=sk_sl,
            q_scale=float(q_scale),
            t_ex_per_req=zero_tex,
            out=fo_4d,
            out_lse=fl_2d,
            return_lse=True,
        )
        has_far = (nc_sl > 0).view(tc, 1)
        far_out[s0:s1].copy_(fo_4d.squeeze(1))
        far_lse[s0:s1].copy_(torch.where(has_far, fl_2d, torch.full_like(fl_2d, float("-inf"))))

    # 5. Exact FP32 online-softmax merge of far IsoCast + local exact + optional dynamic sink & gate
    merged, _ = b12x_isocast.merge_attention_lse(
        far_out, far_lse, loc_out, loc_lse, sink=sink, gate=gate
    )
    out.copy_(torch.where(active.view(t_max, 1, 1), merged, torch.zeros_like(merged)))

    # 6. Append newest exact tail tokens into the circular continuation ring (after local attention reads prior ring)
    if not is_verify:
        b12x_isocast.commit_and_pack_pages_128(
            k_new=k,
            v_new=v,
            k_raw_ring=k_raw_state,
            v_raw_ring=v_raw_state,
            lam_d_state=lam_d_state,
            signs_q_state=signs_q_state,
            signs_k_state=signs_k_state,
            pool=pool,
            page_table=page_table,
            positions=positions,
            req_ids=req_ids,
            accept_mask=accept_mask,
            state_rows=state_rows,
            starts=starts,
            query_start_loc=query_start_loc,
            end_positions=end_positions,
            signs=signs,
            stride_m=int(stride_m),
            d_rot=0,
            pack_pages=False,
            append_ring=True,
        )


@_isocast_global_attention_op.register_fake
def _isocast_global_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    k_raw_state: torch.Tensor,
    v_raw_state: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    page_table: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    signs: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    kappa_t2: float,
    mono_alpha: float,
    mono_eps_mult: float,
    stride_m: int,
    q_scale: float,
    local_window: int,
    max_far_cells: int,
    is_verify: bool,
    relative_logits: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> None:
    torch._check(q.ndim == 3 and out.ndim == 3, lambda: "q and out must be 3D [T, H_q, D]")
    return None


@torch.library.custom_op(
    "hyperflare_isocast::commit_accepted",
    mutates_args=(
        "plane_p1",
        "cell_stats",
        "plane_mo",
        "plane_v",
        "s_V",
        "plane_k_lsb",
        "k_raw_state",
        "v_raw_state",
        "lam_d_state",
        "signs_q_state",
        "signs_k_state",
    ),
)
def _isocast_commit_accepted_op(
    k: torch.Tensor,
    v: torch.Tensor,
    counts: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    k_raw_state: torch.Tensor,
    v_raw_state: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    page_table: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    signs: torch.Tensor,
    stride_m: int,
) -> None:
    """Zero-host-sync commit of accepted speculative draft tokens into IsoCast pages and exact ring."""
    t_max = int(k.shape[0])
    if t_max == 0:
        return
    if k.device.type != "cuda":
        ring_cap = int(k_raw_state.shape[2])
        b = int(state_rows.shape[0])
        for bi in range(b):
            cnt = min(int(counts[bi].item()), int(lengths[bi].item()))
            if cnt <= 0:
                continue
            row = int(state_rows[bi].item())
            st = int(starts[bi].item())
            q0 = int(query_start_loc[bi].item())
            keep = min(cnt, ring_cap)
            src_k = k[q0 + cnt - keep : q0 + cnt].permute(1, 0, 2)
            src_v = v[q0 + cnt - keep : q0 + cnt].permute(1, 0, 2)
            dst_idx = torch.arange(st + cnt - keep, st + cnt, dtype=torch.long) % ring_cap
            k_raw_state[row, :, dst_idx, :] = src_k
            v_raw_state[row, :, dst_idx, :] = src_v
        return

    pool = b12x_isocast.pool_from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )
    req_ids, positions, accept_mask = _expand_metadata_gpu(
        starts, lengths, query_start_loc, t_max, counts=counts
    )
    eff_counts = torch.minimum(counts.to(torch.int32), lengths.to(torch.int32)).clamp_min(0)
    end_positions = (starts.to(torch.int32) + eff_counts).contiguous()
    b12x_isocast.commit_and_pack_pages_128(
        k_new=k,
        v_new=v,
        k_raw_ring=k_raw_state,
        v_raw_ring=v_raw_state,
        lam_d_state=lam_d_state,
        signs_q_state=signs_q_state,
        signs_k_state=signs_k_state,
        pool=pool,
        page_table=page_table,
        positions=positions,
        req_ids=req_ids,
        accept_mask=accept_mask,
        state_rows=state_rows,
        starts=starts,
        query_start_loc=query_start_loc,
        end_positions=end_positions,
        signs=signs,
        stride_m=int(stride_m),
        d_rot=0,
        pack_pages=True,
        append_ring=True,
    )


@_isocast_commit_accepted_op.register_fake
def _isocast_commit_accepted_fake(
    k: torch.Tensor,
    v: torch.Tensor,
    counts: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    k_raw_state: torch.Tensor,
    v_raw_state: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    page_table: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    signs: torch.Tensor,
    stride_m: int,
) -> None:
    torch._check(k.ndim == 3 and v.ndim == 3, lambda: "k and v must be 3D [T, H_kv, D]")
    return None


class PreparedIsoCastAttention(nn.Module):
    """Prepared IsoCast v3 page-local attention for global layers in Ergo and Inkling 2."""

    def __init__(
        self,
        *,
        pool,
        prefix: str,
        page_tokens: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        mode: str,
        preset: str = "balanced",
        epsilon: float | None = None,
        sink_tokens: int = 0,
        local_window: int = ERGO_LOCAL_WINDOW,
        q_scale: float | None = None,
        max_far_cells: int = 512,
        max_active_tokens: int = 64,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported IsoCast attention mode: {mode!r}")
        self.cfg = b12x_isocast.resolve_isocast_config(
            preset=preset,
            epsilon=epsilon,
            head_dim=head_dim,
            sink_tokens=sink_tokens,
            local_tokens=local_window,
        )
        self.mode = mode
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.q_scale = float(q_scale) if q_scale is not None else (head_dim ** -0.5)
        self.max_far_cells = int(max_far_cells)
        if self.max_far_cells < page_tokens // 32:
            raise ValueError("max_far_cells must cover at least one page")

        planes = pool.isocast_kv_views(
            prefix, page_tokens=page_tokens, kv_heads=num_kv_heads, head_dim=head_dim
        )
        cont = pool.isocast_continuation_views(prefix)
        dev = planes[0].device if device is None else torch.device(device)

        self.plane_p1, self.cell_stats, self.plane_mo, self.plane_v, self.s_V, self.plane_k_lsb = planes
        self.k_raw_state = cont["k_raw"]
        self.v_raw_state = cont["v_raw"]
        self.lam_d_state = cont["lam_d"]
        self.signs_q_state = cont["signs_q"]
        self.signs_k_state = cont["signs_k"]
        self.register_buffer("signs", b12x_isocast.get_rademacher(head_dim, dev).clone(), persistent=False)

        if dev.type == "cuda" and b12x_isocast.is_supported(dev):
            pc = page_tokens // 32
            # Bound workspace prewarm by active graph slice width (never virtual reserved_region rows!)
            active_cap = min(max(1, int(max_active_tokens)), _FAR_CHUNK_TOKENS)
            b12x_isocast.prewarm(
                dev,
                dims=(head_dim,),
                include_paged=True,
                page_cells_variants=(pc,),
                max_bh=active_cap * num_kv_heads,
                group_size=num_q_heads // num_kv_heads,
                max_cells=self.max_far_cells,
                max_exact_tokens=0,
            )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        page_table: torch.Tensor,
        state_rows: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        relative_logits: Optional[torch.Tensor] = None,
        sink: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out_buf = torch.empty_like(q) if out is None else out
        _isocast_global_attention_op(
            q,
            k,
            v,
            self.plane_p1,
            self.cell_stats,
            self.plane_mo,
            self.plane_v,
            self.s_V,
            self.plane_k_lsb,
            self.k_raw_state,
            self.v_raw_state,
            self.lam_d_state,
            self.signs_q_state,
            self.signs_k_state,
            page_table,
            state_rows,
            starts,
            lengths,
            query_start_loc,
            self.signs,
            out_buf,
            eps=float(self.cfg.eps),
            kappa_t2=float(self.cfg.kappa_t2),
            mono_alpha=float(self.cfg.mono_alpha),
            mono_eps_mult=float(self.cfg.mono_eps_mult),
            stride_m=int(self.cfg.stride_m),
            q_scale=float(self.q_scale),
            local_window=int(self.cfg.local_tokens),
            max_far_cells=int(self.max_far_cells),
            is_verify=(self.mode == "verify"),
            relative_logits=relative_logits,
            sink=sink,
            gate=gate,
        )
        return out_buf

    def commit(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        counts: torch.Tensor,
        *,
        page_table: torch.Tensor,
        state_rows: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> None:
        """Commit accepted speculative draft tokens into IsoCast 128-token pages and exact ring."""
        _isocast_commit_accepted_op(
            k,
            v,
            counts,
            self.plane_p1,
            self.cell_stats,
            self.plane_mo,
            self.plane_v,
            self.s_V,
            self.plane_k_lsb,
            self.k_raw_state,
            self.v_raw_state,
            self.lam_d_state,
            self.signs_q_state,
            self.signs_k_state,
            page_table,
            state_rows,
            starts,
            lengths,
            query_start_loc,
            self.signs,
            stride_m=int(self.cfg.stride_m),
        )


__all__ = [
    "ERGO_EXACT_TAIL_TOKENS",
    "ERGO_LOCAL_WINDOW",
    "INKLING2_EXACT_TAIL_TOKENS",
    "INKLING2_LOCAL_WINDOW",
    "PAGE_TOKENS",
    "PreparedIsoCastAttention",
]
