# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared masked stores into caller-owned verification probability buffers."""

from __future__ import annotations

import contextlib
import ctypes
import itertools
import sys
import threading
import weakref

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor, is_fake
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.preparation.triton import launch_triton, prepare_triton

_MASK_BLOCK = 4096
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_Y = 65535
_MIN_LIMIT_OFFSET = -(1 << 31)
_MAX_LIMIT_OFFSET = (1 << 31) - 1
_STAGE_TOKEN_COUNTER = itertools.count(1)
_STAGED_SPANS: dict[
    int, tuple[weakref.ref, tuple[tuple[int, int, int], tuple[int, int] | None], int, tuple[int, int] | None]
] = {}
_STAGED_TRANSIENT_SPANS: dict[int, tuple[tuple[int, int, int], tuple[int, int] | None]] = {}
_TRANSIENT_PROVENANCE: dict[
    int,
    tuple[
        tuple[tuple[int, int, int], tuple[int, int] | None],
        weakref.ref,
        tuple[tuple[int, int, int], tuple[int, int] | None],
        tuple[tuple[int, int, int], tuple[int, int] | None],
        tuple[tuple[int, int, int], tuple[int, int] | None],
        int,
        tuple[tuple[tuple[int, int, int], tuple[int, int] | None], ...],
        tuple[int, int, object] | None,
    ],
] = {}
_PENDING_STAGED_SPANS: dict[
    int,
    tuple[
        weakref.ref,
        tuple[tuple[int, int, int], tuple[int, int] | None],
        tuple[tuple[tuple[int, int, int], tuple[int, int] | None], ...],
    ],
] = {}
_PENDING_DEST_PROVENANCE: dict[
    tuple[int, int],
    tuple[
        weakref.ref,
        tuple[tuple[int, int, int], tuple[int, int] | None],
        tuple[tuple[tuple[int, int, int], tuple[int, int] | None], ...],
    ],
] = {}
_REGISTRY_LOCK = threading.RLock()
_STAGED_FINALIZERS: dict[int, weakref.finalize] = {}
_STAGED_TRANSIENT_FINALIZERS: dict[int, weakref.finalize] = {}
_PROVENANCE_FINALIZERS: dict[int, weakref.finalize] = {}


def _transient_writeback_span(post_tensor: torch.Tensor, orig_storage, orig_span):
    inner, _ = _unwrap_tensor(post_tensor)
    post_off = inner.storage_offset() * inner.element_size()
    post_nbytes = inner.untyped_storage().nbytes()
    (os, olo, _ohi), oa = orig_span
    wb_lo = max(0, olo - post_off)
    wb_hi = min(orig_storage.nbytes(), wb_lo + post_nbytes)
    if wb_hi <= wb_lo:
        return orig_span
    if oa is not None:
        base_addr = oa[0] - olo
        wb_addr = (base_addr + wb_lo, base_addr + wb_hi)
    else:
        wb_addr = None
    return (os, wb_lo, wb_hi), wb_addr


def _enclosing_exec_frame_key() -> tuple[int, int, object] | None:
    try:
        frame = sys._getframe(1)
    except ValueError:
        return None
    this_file = __file__.replace("\\", "/")
    while frame is not None:
        filename = frame.f_code.co_filename.replace("\\", "/")
        name = frame.f_code.co_name
        if (
            filename != this_file
            and name != "__torch_dispatch__"
            and "/torch/_library/" not in filename
            and "/torch/_ops.py" not in filename
            and "/torch/_higher_order_ops/" not in filename
            and "/torch/_dynamo/eval_frame.py" not in filename
            and "/torch/_compile.py" not in filename
        ):
            return (threading.get_ident(), id(frame), frame.f_code)
        frame = frame.f_back
    return None


def _is_exec_frame_active(frame_key: tuple[int, int, object] | None) -> bool:
    if frame_key is None:
        return True
    tid, frame_id, code_obj = frame_key
    frame = sys._current_frames().get(tid)
    while frame is not None:
        if id(frame) == frame_id and frame.f_code is code_obj:
            return True
        frame = frame.f_back
    return False


def _prune_stale_transient_provenance() -> None:
    with _REGISTRY_LOCK:
        if not _TRANSIENT_PROVENANCE:
            return
        stale_keys = [
            key
            for key, prov in list(_TRANSIENT_PROVENANCE.items())
            if prov[1]() is None or not _is_exec_frame_active(prov[7])
        ]
        for key in stale_keys:
            _TRANSIENT_PROVENANCE.pop(key, None)
            pfin = _PROVENANCE_FINALIZERS.pop(key, None)
            if pfin is not None and pfin.alive:
                pfin.detach()


def _merge_dirty_spans(spans) -> tuple:
    by_storage: dict[int, list[tuple[int, int, int | None]]] = {}
    for (s, lo, hi), a in spans:
        if lo >= hi:
            continue
        base_addr = None if a is None else a[0] - lo
        by_storage.setdefault(s, []).append((lo, hi, base_addr))
    merged = []
    for s, intervals in by_storage.items():
        intervals.sort()
        cur_lo, cur_hi, cur_base = intervals[0]
        for lo, hi, base_addr in intervals[1:]:
            if lo <= cur_hi and base_addr == cur_base:
                cur_hi = max(cur_hi, hi)
            else:
                addr_span = None if cur_base is None else (cur_base + cur_lo, cur_base + cur_hi)
                merged.append(((s, cur_lo, cur_hi), addr_span))
                cur_lo, cur_hi, cur_base = lo, hi, base_addr
        addr_span = None if cur_base is None else (cur_base + cur_lo, cur_base + cur_hi)
        merged.append(((s, cur_lo, cur_hi), addr_span))
    return tuple(merged)


def _resolve_transient_spans(span) -> list:
    spans = [span]
    (s, lo, hi), a = span
    if lo >= hi:
        return spans
    span_len = hi - lo
    with _REGISTRY_LOCK:
        _prune_stale_transient_provenance()
        entries = list(_TRANSIENT_PROVENANCE.values())
    for trans_span, orig_ref, orig_span, _, _, _, _, _ in entries:
        (ts, tlo, _thi), ta = trans_span
        (os, olo, ohi), oa = orig_span
        if s == ts:
            orig_storage = orig_ref()
            delta = lo - tlo
            orig_lo = olo + delta
            max_bytes = ohi if orig_storage is None else orig_storage.nbytes()
            if orig_lo >= 0 and orig_lo + span_len <= max_bytes:
                mapped_storage = (os, orig_lo, orig_lo + span_len)
                mapped_addr = None if oa is None else (oa[0] + delta, oa[0] + delta + span_len)
                spans.append((mapped_storage, mapped_addr))
        elif _spans_overlap(trans_span, span):
            if a is not None and ta is not None:
                rel_lo = max(0, a[0] - ta[0])
                rel_hi = min(ohi - olo, a[1] - ta[0])
            else:
                rel_lo, rel_hi = 0, ohi - olo
            if rel_lo < rel_hi:
                mapped_storage = (os, olo + rel_lo, olo + rel_hi)
                mapped_addr = None if oa is None else (oa[0] + rel_lo, oa[0] + rel_hi)
                spans.append((mapped_storage, mapped_addr))
    return spans


def _resolve_original_storage_and_span(tensor: torch.Tensor, span):
    inner, _ = _unwrap_tensor(tensor)
    cdata = inner.untyped_storage()._cdata
    with _REGISTRY_LOCK:
        _prune_stale_transient_provenance()
        prov = _TRANSIENT_PROVENANCE.get(cdata)
    if prov is not None:
        orig_storage = prov[1]()
        if orig_storage is not None:
            (_ts, tlo, _thi), _ta = prov[0]
            (os, olo, _ohi), oa = prov[2]
            (_s, lo, hi), _a = span
            span_len = hi - lo
            delta = lo - tlo
            orig_lo = olo + delta
            if orig_lo >= 0 and orig_lo + span_len <= orig_storage.nbytes():
                mapped_storage = (os, orig_lo, orig_lo + span_len)
                mapped_addr = None if oa is None else (oa[0] + delta, oa[0] + delta + span_len)
                return orig_storage, (mapped_storage, mapped_addr), prov[6]
    return inner.untyped_storage(), span, ()


def _check_no_uncommitted_transient_alias(tensor: torch.Tensor, span, *, for_write: bool = False) -> None:
    if span[1] is None:
        return
    inner, _ = _unwrap_tensor(tensor)
    cdata = inner.untyped_storage()._cdata
    with _REGISTRY_LOCK:
        _prune_stale_transient_provenance()
        if not _TRANSIENT_PROVENANCE:
            return
        my_entry = _TRANSIENT_PROVENANCE.get(cdata)
        items = list(_TRANSIENT_PROVENANCE.items())
    my_seq = -1 if my_entry is None else my_entry[5]
    my_orig_cdata = cdata if my_entry is None else my_entry[2][0][0]
    resolved = _resolve_transient_spans(span)
    for other_cdata, (
        _trans_span,
        _,
        orig_span,
        other_wb_span,
        other_post_full_span,
        other_seq,
        dirty_spans,
        _,
    ) in items:
        if other_cdata == cdata:
            continue
        if orig_span[0][0] == my_orig_cdata and other_seq <= my_seq:
            continue
        if any(_spans_overlap(ds, rs) for ds in dirty_spans for rs in resolved) and not _spans_overlap(
            other_post_full_span, span
        ):
            raise RuntimeError("probability mask operand aliases uncommitted functionalized snapshot storage")
        if for_write and orig_span[0][0] != my_orig_cdata and any(_spans_overlap(other_wb_span, rs) for rs in resolved):
            raise RuntimeError("probability mask operand aliases uncommitted functionalized snapshot storage")


def _register_transient_provenance(
    post_tensor: torch.Tensor,
    orig_storage,
    orig_span,
    inherited_dirty_spans: tuple = (),
) -> None:
    inner, _ = _unwrap_tensor(post_tensor)
    if inner.is_meta or is_fake(inner):
        return
    post_span = _tensor_byte_span(post_tensor, allow_data_ptr=True)
    if post_span == orig_span:
        return
    post_storage = inner.untyped_storage()
    post_cdata = post_storage._cdata
    owner_frame_key = _enclosing_exec_frame_key()
    my_wb_span = _transient_writeback_span(post_tensor, orig_storage, orig_span)
    post_nbytes = post_storage.nbytes()
    post_start = post_storage.data_ptr()
    post_full_span = ((post_cdata, 0, post_nbytes), (post_start, post_start + post_nbytes))
    with _REGISTRY_LOCK:
        _prune_stale_transient_provenance()
        for other_cdata, prov in list(_TRANSIENT_PROVENANCE.items()):
            if other_cdata == post_cdata or prov[2][0][0] == orig_storage._cdata:
                continue
            if any(_spans_overlap(my_wb_span, ds) for ds in prov[6]):
                raise RuntimeError("probability mask operand aliases uncommitted functionalized snapshot storage")
        dirty_inputs = [orig_span, *inherited_dirty_spans]
        existing = _TRANSIENT_PROVENANCE.get(post_cdata)
        if existing is not None and existing[2][0][0] == orig_storage._cdata:
            dirty_inputs.extend(existing[6])
        dirty_spans = _merge_dirty_spans(dirty_inputs)
        old_pfin = _PROVENANCE_FINALIZERS.pop(post_cdata, None)
        if old_pfin is not None and old_pfin.alive:
            old_pfin.detach()
        _TRANSIENT_PROVENANCE[post_cdata] = (
            post_span,
            weakref.ref(orig_storage),
            orig_span,
            my_wb_span,
            post_full_span,
            next(_STAGE_TOKEN_COUNTER),
            dirty_spans,
            owner_frame_key,
        )
        pfin_ref: list[weakref.finalize | None] = [None]

        def _cleanup_prov(key: int = post_cdata, expected: list[weakref.finalize | None] = pfin_ref) -> None:
            with _REGISTRY_LOCK:
                if _PROVENANCE_FINALIZERS.get(key) is expected[0]:
                    _PROVENANCE_FINALIZERS.pop(key, None)
                    _TRANSIENT_PROVENANCE.pop(key, None)

        pfin = weakref.finalize(post_storage, _cleanup_prov)
        pfin_ref[0] = pfin
        _PROVENANCE_FINALIZERS[post_cdata] = pfin


def _save_pending_dest_provenance(mask_token: int, destination: torch.Tensor, dst_span) -> None:
    if mask_token <= 0:
        return
    inner, _ = _unwrap_tensor(destination)
    if inner.is_meta or is_fake(inner):
        return
    orig_storage, orig_span, inherited_dirty = _resolve_original_storage_and_span(destination, dst_span)
    key = (threading.get_ident(), mask_token)
    ref_box: list[weakref.ref | None] = [None]

    def _drop(_ref, k: tuple[int, int] = key, expected: list[weakref.ref | None] = ref_box) -> None:
        with _REGISTRY_LOCK:
            cur = _PENDING_DEST_PROVENANCE.get(k)
            if cur is not None and cur[0] is expected[0]:
                _PENDING_DEST_PROVENANCE.pop(k, None)

    with _REGISTRY_LOCK:
        sref = weakref.ref(orig_storage, _drop)
        ref_box[0] = sref
        _PENDING_DEST_PROVENANCE[key] = (sref, orig_span, inherited_dirty)
_CU_STREAM_CAPTURE_INFO = None
_CU_STREAM_CAPTURE_INFO_LOADED = False


def _load_cu_stream_capture_info():
    global _CU_STREAM_CAPTURE_INFO, _CU_STREAM_CAPTURE_INFO_LOADED
    if _CU_STREAM_CAPTURE_INFO_LOADED:
        return _CU_STREAM_CAPTURE_INFO
    _CU_STREAM_CAPTURE_INFO_LOADED = True
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        fn = getattr(libcuda, "cuStreamGetCaptureInfo_v2", None)
        if fn is not None:
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            _CU_STREAM_CAPTURE_INFO = fn
    except OSError:
        _CU_STREAM_CAPTURE_INFO = None
    return _CU_STREAM_CAPTURE_INFO


def _stream_capture_id(tensor: torch.Tensor) -> tuple[int, int] | None:
    inner, _ = _unwrap_tensor(tensor)
    if not inner.is_cuda or inner.is_meta or is_fake(inner):
        return None
    device = inner.device
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            return None
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        fn = _load_cu_stream_capture_info()
        if fn is not None:
            status = ctypes.c_int(0)
            cid = ctypes.c_uint64(0)
            rc = fn(ctypes.c_void_p(stream_ptr), ctypes.byref(status), ctypes.byref(cid), None, None, None)
            if rc == 0 and status.value != 0 and cid.value != 0:
                return (dev_idx, int(cid.value))
        return (dev_idx, -next(_STAGE_TOKEN_COUNTER))


def _reset_staged_marker(marker: torch.Tensor | None) -> None:
    if (
        isinstance(marker, torch.Tensor)
        and not marker.is_meta
        and not is_fake(marker)
        and not marker.is_inference()
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
    ):
        marker.zero_()


def _evict_staged_token(stage_token: int) -> None:
    with _REGISTRY_LOCK:
        _STAGED_SPANS.pop(stage_token, None)
        _STAGED_TRANSIENT_SPANS.pop(stage_token, None)
        _PENDING_STAGED_SPANS.pop(stage_token, None)
        for key in [k for k in list(_PENDING_DEST_PROVENANCE) if k[1] == stage_token]:
            _PENDING_DEST_PROVENANCE.pop(key, None)
        fin = _STAGED_FINALIZERS.pop(stage_token, None)
        if fin is not None and fin.alive:
            fin.detach()
        tfin = _STAGED_TRANSIENT_FINALIZERS.pop(stage_token, None)
        if tfin is not None and tfin.alive:
            tfin.detach()


def _invalidate_overlapping_staged(span, *, exclude_token: int | None = None) -> None:
    if span[1] is None:
        return
    with _REGISTRY_LOCK:
        overlapping = [
            tok
            for tok, (_, rec_span, _, _) in list(_STAGED_SPANS.items())
            if tok != exclude_token and _spans_overlap(rec_span, span)
        ]
        overlapping.extend(
            tok
            for tok, trans_span in list(_STAGED_TRANSIENT_SPANS.items())
            if tok != exclude_token and _spans_overlap(trans_span, span)
        )
        overlapping.extend(
            tok
            for tok, (_, pend_span, _) in list(_PENDING_STAGED_SPANS.items())
            if tok != exclude_token and _spans_overlap(pend_span, span)
        )
        for tok in set(overlapping):
            _evict_staged_token(tok)


def _clear_staged_span(
    stage_token: int | None,
    snapshot: torch.Tensor | None = None,
    *,
    invalidate_overlapping: bool = False,
) -> None:
    if stage_token is not None:
        _evict_staged_token(stage_token)
    if invalidate_overlapping and isinstance(snapshot, torch.Tensor):
        inner, _ = _unwrap_tensor(snapshot)
        if not inner.is_meta and not is_fake(inner):
            try:
                snap_span = _tensor_byte_span(snapshot, allow_data_ptr=True)
            except ValueError:
                return
            _invalidate_overlapping_staged(snap_span)


def _record_staged_span_for_storage(
    stage_token: int,
    storage,
    snap_span,
    expected_gen: int,
    *,
    capture_id: tuple[int, int] | None = None,
) -> None:
    with _REGISTRY_LOCK:
        _invalidate_overlapping_staged(snap_span, exclude_token=stage_token)
        old_fin = _STAGED_FINALIZERS.pop(stage_token, None)
        if old_fin is not None and old_fin.alive:
            old_fin.detach()
        old_tfin = _STAGED_TRANSIENT_FINALIZERS.pop(stage_token, None)
        if old_tfin is not None and old_tfin.alive:
            old_tfin.detach()
        _STAGED_TRANSIENT_SPANS.pop(stage_token, None)
        _PENDING_STAGED_SPANS.pop(stage_token, None)
        _STAGED_SPANS[stage_token] = (weakref.ref(storage), snap_span, expected_gen, capture_id)
        fin_ref: list[weakref.finalize | None] = [None]

        def _cleanup(tok: int = stage_token, expected: list[weakref.finalize | None] = fin_ref) -> None:
            with _REGISTRY_LOCK:
                if _STAGED_FINALIZERS.get(tok) is expected[0]:
                    _STAGED_FINALIZERS.pop(tok, None)
                    _STAGED_SPANS.pop(tok, None)
                    _STAGED_TRANSIENT_SPANS.pop(tok, None)
                    _PENDING_STAGED_SPANS.pop(tok, None)
                    tfin = _STAGED_TRANSIENT_FINALIZERS.pop(tok, None)
                    if tfin is not None and tfin.alive:
                        tfin.detach()

        fin = weakref.finalize(storage, _cleanup)
        fin_ref[0] = fin
        _STAGED_FINALIZERS[stage_token] = fin


def _set_pending_staged_span(stage_token: int, storage, snap_span, inherited_dirty: tuple = ()) -> None:
    ref_box: list[weakref.ref | None] = [None]

    def _drop_pending(_ref, tok: int = stage_token, expected: list[weakref.ref | None] = ref_box) -> None:
        with _REGISTRY_LOCK:
            cur = _PENDING_STAGED_SPANS.get(tok)
            if cur is not None and cur[0] is expected[0]:
                _PENDING_STAGED_SPANS.pop(tok, None)

    with _REGISTRY_LOCK:
        sref = weakref.ref(storage, _drop_pending)
        ref_box[0] = sref
        _PENDING_STAGED_SPANS[stage_token] = (sref, snap_span, inherited_dirty)


def _begin_staged_span(stage_token: int, snapshot: torch.Tensor, snap_span) -> None:
    inner, _ = _unwrap_tensor(snapshot)
    if inner.is_meta or is_fake(inner):
        return
    orig_storage, orig_span, inherited_dirty = _resolve_original_storage_and_span(snapshot, snap_span)
    with _REGISTRY_LOCK:
        _evict_staged_token(stage_token)
        _invalidate_overlapping_staged(orig_span)
        if orig_span != snap_span:
            _invalidate_overlapping_staged(snap_span)
        _set_pending_staged_span(stage_token, orig_storage, orig_span, inherited_dirty)


def _commit_staged_span(
    stage_token: int,
    snapshot: torch.Tensor,
    staged_marker: torch.Tensor | None,
    *,
    fail_on_missing_pending: bool = False,
    fallback_span=None,
) -> None:
    expected_gen = 0
    if staged_marker is not None:
        marker_inner, _ = _unwrap_tensor(staged_marker)
        if not marker_inner.is_meta and not is_fake(marker_inner):
            expected_gen = int(marker_inner.item())
    capture_id = _stream_capture_id(snapshot)
    inner, _ = _unwrap_tensor(snapshot)
    is_real = not inner.is_meta and not is_fake(inner)
    post_span = _tensor_byte_span(snapshot, allow_data_ptr=True) if is_real else None
    post_storage = inner.untyped_storage() if is_real else None
    with _REGISTRY_LOCK:
        pending = _PENDING_STAGED_SPANS.pop(stage_token, None)
        if pending is None:
            if fail_on_missing_pending:
                if fallback_span is not None:
                    _invalidate_overlapping_staged(fallback_span)
                if post_span is not None and post_span != fallback_span:
                    _invalidate_overlapping_staged(post_span)
                _evict_staged_token(stage_token)
                _reset_staged_marker(staged_marker)
                raise RuntimeError("overlapping probability mask snapshot was concurrently modified during stage()")
            return
        storage_ref, snap_span, inherited_dirty = pending
        storage = storage_ref()
        if storage is None:
            return
        _record_staged_span_for_storage(
            stage_token,
            storage,
            snap_span,
            expected_gen,
            capture_id=capture_id,
        )
        if is_real and post_span != snap_span:
            try:
                _register_transient_provenance(snapshot, storage, snap_span, inherited_dirty)
            except Exception:
                _evict_staged_token(stage_token)
                raise
            tfin_ref: list[weakref.finalize | None] = [None]

            def _cleanup_transient(tok: int = stage_token, expected: list[weakref.finalize | None] = tfin_ref) -> None:
                with _REGISTRY_LOCK:
                    if _STAGED_TRANSIENT_FINALIZERS.get(tok) is expected[0]:
                        _STAGED_TRANSIENT_FINALIZERS.pop(tok, None)
                        _STAGED_TRANSIENT_SPANS.pop(tok, None)

            _STAGED_TRANSIENT_SPANS[stage_token] = post_span
            tfin = weakref.finalize(post_storage, _cleanup_transient)
            tfin_ref[0] = tfin
            _STAGED_TRANSIENT_FINALIZERS[stage_token] = tfin


@triton.jit
def _mask_probabilities(
    Source,
    Destination,
    Valid,
    Limits,
    Dummy,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    columns = tl.cast(COLUMNS, tl.int64)
    vocab = tl.cast(VOCAB, tl.int64)
    row = row_col // columns
    column = row_col % columns
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row).to(tl.int64)
        limit_offset = tl.cast(LIMIT_OFFSET, tl.int64)
        valid = valid & (column + limit_offset < limit)
    token = block * tl.cast(BLOCK, tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
    inside = token < vocab
    offset = row_col * vocab + token
    if valid:
        value = tl.load(Source + offset, inside, other=0.0, eviction_policy="evict_first")
        tl.store(Destination + offset, value, inside)
    else:
        dummy = tl.load(Dummy + token, inside, other=0.0)
        tl.store(Destination + offset, dummy, inside)


@triton.jit
def _mask_invalid_probabilities(
    Probabilities,
    Valid,
    Limits,
    Dummy,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0).to(tl.int64)
    columns = tl.cast(COLUMNS, tl.int64)
    vocab = tl.cast(VOCAB, tl.int64)
    row = row_col // columns
    column = row_col % columns
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row).to(tl.int64)
        limit_offset = tl.cast(LIMIT_OFFSET, tl.int64)
        valid = valid & (column + limit_offset < limit)
    if valid:
        return
    block = tl.program_id(1).to(tl.int64)
    token = block * tl.cast(BLOCK, tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
    inside = token < vocab
    offset = row_col * vocab + token
    dummy = tl.load(Dummy + token, inside, other=0.0)
    tl.store(Probabilities + offset, dummy, inside)


@triton.jit
def _mask_probabilities_inplace(
    Buffer,
    Valid,
    Limits,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0).to(tl.int64)
    columns = tl.cast(COLUMNS, tl.int64)
    vocab = tl.cast(VOCAB, tl.int64)
    row = row_col // columns
    column = row_col % columns
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row).to(tl.int64)
        limit_offset = tl.cast(LIMIT_OFFSET, tl.int64)
        valid = valid & (column + limit_offset < limit)
    if valid:
        return
    block = tl.program_id(1).to(tl.int64)
    token = block * tl.cast(BLOCK, tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
    inside = token < vocab
    offset = row_col * vocab + token
    tl.store(Buffer + offset, (token == 0).to(tl.float32), inside)


def _unwrap_tensor(value: torch.Tensor) -> tuple[torch.Tensor, bool]:
    inner = value
    wrapped = False
    while True:
        if isinstance(inner, FunctionalTensor):
            wrapped = True
            inner = inner.elem
        elif torch._is_functional_tensor(inner):
            wrapped = True
            torch._sync(inner)
            inner = torch._from_functional_tensor(inner)
        elif torch._C._functorch.is_functorch_wrapped_tensor(inner):
            wrapped = True
            inner = torch._C._functorch.get_unwrapped(inner)
        else:
            return inner, wrapped


def _check_tensor_types(operands: tuple[torch.Tensor, ...]) -> None:
    if any(not isinstance(value, torch.Tensor) for value in operands):
        raise TypeError("probability mask operands must be torch.Tensor instances")
    if any(value.layout != torch.strided or value.is_nested for value in operands):
        raise ValueError("probability mask operands must be strided non-nested tensors")
    if not torch.compiler.is_compiling():
        unwrapped = []
        for value in operands:
            if value.is_neg() or value.is_conj():
                raise ValueError("probability mask operands must not be lazy negated or conjugated views")
            inner, wrapped = _unwrap_tensor(value)
            if inner.is_neg() or inner.is_conj():
                raise ValueError("probability mask operands must not be lazy negated or conjugated views")
            unwrapped.append((inner, wrapped))
        if get_proxy_mode() is None:
            modes = {inner.fake_mode if isinstance(inner, FakeTensor) else None for inner, _ in unwrapped}
            if len(modes) != 1:
                raise ValueError("probability mask operands must share one real or FakeTensorMode")
            for inner, _ in unwrapped:
                if not inner.is_meta and not is_fake(inner):
                    if inner.numel() > 0 and inner.data_ptr() % inner.element_size():
                        raise ValueError("probability mask operands require naturally aligned data pointers")


def _tensor_byte_span(value: torch.Tensor, *, allow_data_ptr: bool = True):
    inner, _ = _unwrap_tensor(value)
    shape = inner.shape
    strides = inner.stride()
    if any(stride < 0 for stride in strides):
        raise ValueError("probability mask operands require non-negative strides")
    elem_size = inner.element_size()
    if any(size == 0 for size in shape):
        span_bytes = 0
    else:
        max_elem_offset = sum((size - 1) * stride for size, stride in zip(shape, strides) if size > 1)
        span_bytes = (max_elem_offset + 1) * elem_size
    offset = inner.storage_offset() * elem_size
    if span_bytes > 0 and not inner.is_meta and not is_fake(inner):
        if offset + span_bytes > inner.untyped_storage().nbytes():
            raise ValueError("probability mask operand exceeds its backing storage bounds")
    storage_span = (inner.untyped_storage()._cdata, offset, offset + span_bytes)
    addr_span = None
    if allow_data_ptr and not inner.is_meta and not is_fake(inner):
        start = inner.data_ptr()
        if span_bytes > 0 and start % elem_size:
            raise ValueError("probability mask operands require naturally aligned data pointers")
        addr_span = (start, start + span_bytes)
    return storage_span, addr_span


def _spans_overlap(first, second) -> bool:
    (s0, lo0, hi0), a0 = first
    (s1, lo1, hi1), a1 = second
    if lo0 >= hi0 or lo1 >= hi1:
        return False
    if s0 == s1 and lo0 < hi1 and lo1 < hi0:
        return True
    if (
        a0 is not None
        and a1 is not None
        and a0[0] < a0[1]
        and a1[0] < a1[1]
        and a0[0] < a1[1]
        and a1[0] < a0[1]
    ):
        return True
    return False


def _validate_runtime_storage(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor,
    limits: torch.Tensor | None,
    dummy: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    device_index: int,
    require_staged: bool = False,
    stage_token: int = 0,
    staged_marker: torch.Tensor | None = None,
) -> None:
    expected_shape = (batch, columns, vocab)
    expected_device = torch.device(device_type) if device_index < 0 else torch.device(device_type, device_index)
    operands = (source, destination, valid, dummy) if limits is None else (source, destination, valid, limits, dummy)
    device = source.device
    if device != expected_device:
        raise ValueError(f"probability mask operands must reside on {expected_device}, got {device}")
    if any(value.device != device for value in operands):
        raise ValueError("probability mask operands must share one device")
    for value in operands:
        if value.layout != torch.strided or value.is_nested:
            raise ValueError("probability mask operands must be strided non-nested tensors")
        if value.is_neg() or value.is_conj():
            raise ValueError("probability mask operands must not be lazy negated or conjugated views")
        inner, _ = _unwrap_tensor(value)
        if inner.is_neg() or inner.is_conj():
            raise ValueError("probability mask operands must not be lazy negated or conjugated views")
        if not inner.is_contiguous():
            raise ValueError("probability mask operands must be contiguous")
    if source.dtype != torch.float32 or tuple(source.shape) != expected_shape:
        raise ValueError(f"probability mask source must have shape {expected_shape}, got {tuple(source.shape)}")
    if destination.dtype != torch.float32 or tuple(destination.shape) != expected_shape:
        raise ValueError(f"probability mask destination must be contiguous float32 with shape {expected_shape}")
    if valid.dtype != torch.bool or tuple(valid.shape) != (batch,):
        raise ValueError(f"probability mask valid must be contiguous bool with shape ({batch},)")
    if dummy.dtype != torch.float32 or tuple(dummy.shape) != (vocab,):
        raise ValueError(f"probability mask dummy must be contiguous float32 with shape ({vocab},)")
    if (limits is not None) != limited:
        raise ValueError("probability mask limits presence must match the prepared contract")
    if limits is not None:
        expected_limits_dtype = torch.int64 if limits_dtype_bits == 64 else torch.int32
        if limits.dtype != expected_limits_dtype or tuple(limits.shape) != (batch,):
            raise ValueError(
                f"probability mask limits dtype {limits.dtype} and shape {tuple(limits.shape)} "
                f"must match prepared {expected_limits_dtype} with shape ({batch},)"
            )
    src_span = _tensor_byte_span(source, allow_data_ptr=True)
    dst_span = _tensor_byte_span(destination, allow_data_ptr=True)
    src_spans = _resolve_transient_spans(src_span)
    dst_spans = _resolve_transient_spans(dst_span)
    read_others = (source, valid, dummy) if limits is None else (source, valid, limits, dummy)
    for other in read_others:
        other_raw = src_span if other is source else _tensor_byte_span(other, allow_data_ptr=True)
        other_spans = src_spans if other is source else _resolve_transient_spans(other_raw)
        if any(_spans_overlap(ds, os) for ds in dst_spans for os in other_spans):
            raise ValueError("probability mask destination must not overlap read operands")
        _check_no_uncommitted_transient_alias(other, other_raw)
    _check_no_uncommitted_transient_alias(destination, dst_span, for_write=True)
    for output in outputs:
        if output.numel() == 0 or output.device != device:
            continue
        out_spans = _resolve_transient_spans(_tensor_byte_span(output, allow_data_ptr=True))
        if any(_spans_overlap(ss, os) for ss in src_spans for os in out_spans):
            raise ValueError(
                "probability mask snapshot must not overlap workspace outputs"
                if require_staged
                else "probability mask source overlaps workspace output without snapshot"
            )
    if require_staged:
        for ctrl in (valid, limits, dummy):
            if ctrl is not None:
                ctrl_spans = _resolve_transient_spans(_tensor_byte_span(ctrl, allow_data_ptr=True))
                if any(_spans_overlap(ss, cs) for ss in src_spans for cs in ctrl_spans):
                    raise ValueError("probability mask snapshot must not overlap control operands")
        src_inner, _ = _unwrap_tensor(source)
        if not src_inner.is_meta and not is_fake(src_inner):
            with _REGISTRY_LOCK:
                entry = _STAGED_SPANS.get(stage_token) if stage_token > 0 else None
                staged_transient = _STAGED_TRANSIENT_SPANS.get(stage_token) if stage_token > 0 else None
            if entry is None:
                raise RuntimeError("overlapping probability mask requires stage() before execution")
            _, recorded, expected_gen, capture_id = entry
            if capture_id is not None and _stream_capture_id(source) != capture_id:
                raise RuntimeError("overlapping probability mask requires stage() before execution")
            if staged_marker is not None:
                marker_inner, _ = _unwrap_tensor(staged_marker)
                if not marker_inner.is_meta and not is_fake(marker_inner):
                    if expected_gen <= 0 or int(marker_inner.item()) != expected_gen:
                        raise RuntimeError("overlapping probability mask requires stage() before execution")
            if recorded not in src_spans and staged_transient != src_span:
                raise RuntimeError(
                    "overlapping probability mask snapshot storage changed after stage(); call stage() again"
                )
    for ds in dst_spans:
        _invalidate_overlapping_staged(ds)


@torch.library.custom_op("flare::probability_mask_guard_storage", mutates_args=())
def _guard_storage(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor,
    limits: torch.Tensor | None,
    dummy: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    device_index: int,
    require_staged: bool,
    stage_token: int,
    staged_marker: torch.Tensor | None,
) -> None:
    _validate_runtime_storage(
        source,
        destination,
        valid,
        limits,
        dummy,
        outputs,
        batch,
        columns,
        vocab,
        limited,
        limits_dtype_bits,
        device_type,
        device_index,
        require_staged,
        stage_token,
        staged_marker,
    )
    _save_pending_dest_provenance(stage_token, destination, _tensor_byte_span(destination, allow_data_ptr=True))


@_guard_storage.register_fake
def _fake_guard_storage(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor,
    limits: torch.Tensor | None,
    dummy: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    device_index: int,
    require_staged: bool,
    stage_token: int,
    staged_marker: torch.Tensor | None,
) -> None:
    _validate_runtime_storage(
        source,
        destination,
        valid,
        limits,
        dummy,
        outputs,
        batch,
        columns,
        vocab,
        limited,
        limits_dtype_bits,
        device_type,
        device_index,
        require_staged,
        stage_token,
        staged_marker,
    )


_guard_storage.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_guard_storage(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor,
    limits: torch.Tensor | None,
    dummy: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    device_index: int,
    require_staged: bool,
    stage_token: int,
    staged_marker: torch.Tensor | None,
) -> None:
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_guard_storage", "Negative")(_reject_neg_or_conj_guard_storage)
torch.library.impl("flare::probability_mask_guard_storage", "Conjugate")(_reject_neg_or_conj_guard_storage)


@torch.library.custom_op("flare::probability_mask_track_dest", mutates_args=())
def _track_dest_provenance(destination: torch.Tensor, mask_token: int) -> None:
    with _REGISTRY_LOCK:
        pending = _PENDING_DEST_PROVENANCE.pop((threading.get_ident(), mask_token), None)
    if pending is not None:
        orig_ref, orig_span, inherited_dirty = pending
        orig_storage = orig_ref()
        if orig_storage is not None:
            _register_transient_provenance(destination, orig_storage, orig_span, inherited_dirty)
    inner, _ = _unwrap_tensor(destination)
    if not inner.is_meta and not is_fake(inner):
        for ds in _resolve_transient_spans(_tensor_byte_span(destination, allow_data_ptr=True)):
            _invalidate_overlapping_staged(ds)


@_track_dest_provenance.register_fake
def _fake_track_dest_provenance(destination: torch.Tensor, mask_token: int) -> None:
    pass


_track_dest_provenance.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_track_dest(destination: torch.Tensor, mask_token: int) -> None:
    with _REGISTRY_LOCK:
        _PENDING_DEST_PROVENANCE.pop((threading.get_ident(), mask_token), None)
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_track_dest", "Negative")(_reject_neg_or_conj_track_dest)
torch.library.impl("flare::probability_mask_track_dest", "Conjugate")(_reject_neg_or_conj_track_dest)


def _validate_stage_operands(
    source: torch.Tensor,
    snapshot: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
):
    expected_shape = (batch, columns, vocab)
    expected_device = torch.device(device_type) if device_index < 0 else torch.device(device_type, device_index)
    for name, value in (("source", source), ("snapshot", snapshot)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"probability mask {name} must be a torch.Tensor instance")
        if value.layout != torch.strided or value.is_nested:
            raise ValueError(f"probability mask {name} must be a strided non-nested tensor")
        if value.device != expected_device:
            raise ValueError(f"probability mask {name} must reside on {expected_device}, got {value.device}")
        if value.is_neg() or value.is_conj():
            raise ValueError("probability mask operands must not be lazy negated or conjugated views")
        inner, _ = _unwrap_tensor(value)
        if inner.is_neg() or inner.is_conj():
            raise ValueError("probability mask operands must not be lazy negated or conjugated views")
        if inner.dtype != torch.float32 or not inner.is_contiguous() or tuple(inner.shape) != expected_shape:
            raise ValueError(
                f"probability mask {name} must be contiguous float32 with shape {expected_shape}, "
                f"got {inner.dtype} {tuple(inner.shape)}"
            )
    src_span = _tensor_byte_span(source, allow_data_ptr=True)
    snap_span = _tensor_byte_span(snapshot, allow_data_ptr=True)
    src_spans = _resolve_transient_spans(src_span)
    snap_spans = _resolve_transient_spans(snap_span)
    if any(_spans_overlap(ss, sn) for ss in src_spans for sn in snap_spans):
        raise ValueError("probability mask snapshot must not overlap source")
    _check_no_uncommitted_transient_alias(source, src_span)
    _check_no_uncommitted_transient_alias(snapshot, snap_span, for_write=True)
    for other in (valid, limits, dummy):
        if other is not None:
            other_spans = _resolve_transient_spans(_tensor_byte_span(other, allow_data_ptr=True))
            if any(_spans_overlap(sn, os) for sn in snap_spans for os in other_spans):
                raise ValueError("probability mask snapshot must not overlap control operands")
    for output in outputs:
        if output.numel() == 0 or output.device != expected_device:
            continue
        out_spans = _resolve_transient_spans(_tensor_byte_span(output, allow_data_ptr=True))
        if any(_spans_overlap(sn, os) for sn in snap_spans for os in out_spans):
            raise ValueError("probability mask snapshot must not overlap workspace outputs")
    return snap_span


@torch.library.custom_op("flare::probability_mask_guard_stage", mutates_args=())
def _guard_stage(
    source: torch.Tensor,
    snapshot: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
    stage_token: int,
) -> None:
    try:
        snap_span = _validate_stage_operands(
            source, snapshot, valid, limits, dummy, outputs, batch, columns, vocab, device_type, device_index
        )
    except Exception:
        _clear_staged_span(stage_token, snapshot, invalidate_overlapping=True)
        raise
    _begin_staged_span(stage_token, snapshot, snap_span)


@_guard_stage.register_fake
def _fake_guard_stage(
    source: torch.Tensor,
    snapshot: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
    stage_token: int,
) -> None:
    _validate_stage_operands(
        source, snapshot, valid, limits, dummy, outputs, batch, columns, vocab, device_type, device_index
    )


_guard_stage.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_guard_stage(
    source: torch.Tensor,
    snapshot: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
    stage_token: int,
) -> None:
    _clear_staged_span(stage_token, snapshot, invalidate_overlapping=True)
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_guard_stage", "Negative")(_reject_neg_or_conj_guard_stage)
torch.library.impl("flare::probability_mask_guard_stage", "Conjugate")(_reject_neg_or_conj_guard_stage)


@torch.library.custom_op("flare::probability_mask_copy_snapshot", mutates_args=("snapshot",))
def _copy_snapshot(source: torch.Tensor, snapshot: torch.Tensor) -> None:
    with torch.no_grad():
        snapshot.copy_(source)


@_copy_snapshot.register_fake
def _fake_copy_snapshot(source: torch.Tensor, snapshot: torch.Tensor) -> None:
    pass


def _reject_neg_or_conj_copy_snapshot(source: torch.Tensor, snapshot: torch.Tensor) -> None:
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_copy_snapshot", "Negative")(_reject_neg_or_conj_copy_snapshot)
torch.library.impl("flare::probability_mask_copy_snapshot", "Conjugate")(_reject_neg_or_conj_copy_snapshot)


@torch.library.custom_op("flare::probability_mask_mark_staged", mutates_args=())
def _mark_staged(snapshot: torch.Tensor, staged_marker: torch.Tensor | None, stage_token: int) -> None:
    inner, _ = _unwrap_tensor(snapshot)
    is_real = not inner.is_meta and not is_fake(inner)
    fallback_span = _tensor_byte_span(snapshot, allow_data_ptr=True) if is_real else None
    _commit_staged_span(
        stage_token,
        snapshot,
        staged_marker,
        fail_on_missing_pending=is_real,
        fallback_span=fallback_span,
    )


@_mark_staged.register_fake
def _fake_mark_staged(snapshot: torch.Tensor, staged_marker: torch.Tensor | None, stage_token: int) -> None:
    pass


_mark_staged.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_mark_staged(snapshot: torch.Tensor, staged_marker: torch.Tensor | None, stage_token: int) -> None:
    _clear_staged_span(stage_token, snapshot, invalidate_overlapping=True)
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_mark_staged", "Negative")(_reject_neg_or_conj_mark_staged)
torch.library.impl("flare::probability_mask_mark_staged", "Conjugate")(_reject_neg_or_conj_mark_staged)


def _validate_workspace_disjoint(
    source: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
) -> None:
    expected_shape = (batch, columns, vocab)
    expected_device = torch.device(device_type) if device_index < 0 else torch.device(device_type, device_index)
    if source.device != expected_device:
        raise ValueError(f"probability mask source must reside on {expected_device}, got {source.device}")
    if source.layout != torch.strided or source.is_nested:
        raise ValueError("probability mask source must be a strided non-nested tensor")
    if source.is_neg() or source.is_conj():
        raise ValueError("probability mask operands must not be lazy negated or conjugated views")
    inner, _ = _unwrap_tensor(source)
    if inner.is_neg() or inner.is_conj():
        raise ValueError("probability mask operands must not be lazy negated or conjugated views")
    if inner.dtype != torch.float32 or not inner.is_contiguous() or tuple(inner.shape) != expected_shape:
        raise ValueError(f"probability mask source must be contiguous float32 with shape {expected_shape}")
    src_span = _tensor_byte_span(source, allow_data_ptr=True)
    src_spans = _resolve_transient_spans(src_span)
    for output in outputs:
        if output.numel() == 0 or output.device != expected_device:
            continue
        out_spans = _resolve_transient_spans(_tensor_byte_span(output, allow_data_ptr=True))
        if any(_spans_overlap(ss, os) for ss in src_spans for os in out_spans):
            raise ValueError("probability mask source overlaps workspace output without snapshot")


@torch.library.custom_op("flare::probability_mask_guard_workspace", mutates_args=())
def _guard_workspace(
    source: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
) -> None:
    _validate_workspace_disjoint(source, outputs, batch, columns, vocab, device_type, device_index)


@_guard_workspace.register_fake
def _fake_guard_workspace(
    source: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
) -> None:
    _validate_workspace_disjoint(source, outputs, batch, columns, vocab, device_type, device_index)


_guard_workspace.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_guard_workspace(
    source: torch.Tensor,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    device_type: str,
    device_index: int,
) -> None:
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_guard_workspace", "Negative")(_reject_neg_or_conj_guard_workspace)
torch.library.impl("flare::probability_mask_guard_workspace", "Conjugate")(_reject_neg_or_conj_guard_workspace)


def _launch_device_context(*values: torch.Tensor):
    if not values or not values[0].is_cuda:
        return contextlib.nullcontext()
    if torch.compiler.is_dynamo_compiling():
        return torch.cuda.device(values[0].device)
    unwrapped = tuple(_unwrap_tensor(value)[0] for value in values)
    if detect_fake_mode(unwrapped) is not None or any(is_fake(value) for value in unwrapped):
        return contextlib.nullcontext()
    return torch.cuda.device(values[0].device)


def _validate_mask_operands(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor,
    limits: torch.Tensor | None,
    dummy: torch.Tensor,
    *,
    limit_offset: int,
    expected_shape: tuple[int, int, int] | None = None,
    expected_limited: bool | None = None,
    expected_limits_dtype: torch.dtype | None = None,
    expected_device: torch.device | None = None,
    require_source_disjoint: bool = False,
) -> tuple[int, int, int]:
    if type(limit_offset) is not int or not (_MIN_LIMIT_OFFSET <= limit_offset <= _MAX_LIMIT_OFFSET):
        raise ValueError(f"limit_offset must be an int within int32 range, got {limit_offset!r}")
    operands = (source, destination, valid, dummy) if limits is None else (source, destination, valid, limits, dummy)
    _check_tensor_types(operands)
    device = source.device
    if expected_device is not None and device != expected_device:
        raise ValueError(f"probability mask operands must reside on {expected_device}, got {device}")
    if any(value.device != device for value in operands):
        raise ValueError("probability mask operands must share one device")
    if source.ndim != 3 or source.dtype != torch.float32 or not source.is_contiguous():
        raise ValueError("probability mask source must be a contiguous 3D float32 tensor")
    batch, columns, vocab = source.shape
    if vocab <= 0:
        raise ValueError(f"probability mask vocabulary must be positive, got {vocab}")
    if batch * columns > _MAX_GRID_X:
        raise ValueError("probability mask batch * columns exceeds CUDA gridDim.x limit")
    if triton.cdiv(vocab, _MASK_BLOCK) > _MAX_GRID_Y:
        raise ValueError("probability mask vocabulary exceeds CUDA gridDim.y block limit")
    if expected_shape is not None and tuple(source.shape) != expected_shape:
        raise ValueError(f"probability mask source must have shape {expected_shape}, got {tuple(source.shape)}")
    if (
        destination.ndim != 3
        or destination.dtype != torch.float32
        or not destination.is_contiguous()
        or destination.shape != source.shape
    ):
        raise ValueError(
            f"probability mask destination must be contiguous float32 with shape {tuple(source.shape)}"
        )
    if valid.ndim != 1 or valid.dtype != torch.bool or not valid.is_contiguous() or valid.shape != (batch,):
        raise ValueError(f"probability mask valid must be contiguous bool with shape ({batch},)")
    if dummy.ndim != 1 or dummy.dtype != torch.float32 or not dummy.is_contiguous() or dummy.shape != (vocab,):
        raise ValueError(f"probability mask dummy must be contiguous float32 with shape ({vocab},)")
    if expected_limited is not None and (limits is not None) != expected_limited:
        raise ValueError("probability mask limits presence must match the prepared contract")
    if limits is not None:
        if (
            limits.ndim != 1
            or limits.dtype not in (torch.int32, torch.int64)
            or not limits.is_contiguous()
            or limits.shape != (batch,)
        ):
            raise ValueError(f"probability mask limits must be contiguous int32/int64 with shape ({batch},)")
        if expected_limits_dtype is not None and limits.dtype != expected_limits_dtype:
            raise ValueError(
                f"probability mask limits dtype {limits.dtype} does not match prepared {expected_limits_dtype}"
            )
    read_others = [valid, dummy] + ([limits] if limits is not None else [])
    if require_source_disjoint:
        read_others.insert(0, source)
    if destination.numel() > 0:
        for other in read_others:
            if other.numel() > 0 and destination is other:
                raise ValueError("probability mask destination must not overlap read operands")
    if not torch.compiler.is_compiling():
        allow_data_ptr = get_proxy_mode() is None
        _tensor_byte_span(source, allow_data_ptr=allow_data_ptr)
        dst_span = _tensor_byte_span(destination, allow_data_ptr=allow_data_ptr)
        for other in read_others:
            if _spans_overlap(dst_span, _tensor_byte_span(other, allow_data_ptr=allow_data_ptr)):
                raise ValueError("probability mask destination must not overlap read operands")
    return batch, columns, vocab


class PreparedProbabilityMask:
    """Copy admitted columns and fill all others with a valid dummy distribution.

    Probability and destination tensors are contiguous FP32 views. The owner
    retains their storage and the row-validity, limit and dummy tensors through
    replay; validation of those operands belongs to the verification component.
    """

    def __init__(self, source, destination, valid, limits, dummy, *, limit_offset, outputs):
        batch, columns, vocab = _validate_mask_operands(
            source,
            destination,
            valid,
            limits,
            dummy,
            limit_offset=limit_offset,
            require_source_disjoint=False,
        )
        outputs_tuple = tuple(outputs)
        if outputs_tuple:
            _check_tensor_types((source, *outputs_tuple))
        self._workspace_outputs = outputs_tuple
        self._released = False
        self._snapshot = None
        self._staged_marker = None
        self._stage_token = next(_STAGE_TOKEN_COUNTER)
        self.source, self.destination = source, destination
        self.valid, self.limits, self.dummy = valid, limits, dummy
        self.limit_offset = limit_offset
        self._shape = (batch, columns, vocab)
        self._device = source.device
        self._limited = limits is not None
        self._limits_dtype = None if limits is None else limits.dtype
        self.kernel = None

        overlaps = False
        targets = (*outputs_tuple, destination)
        if not torch.compiler.is_compiling():
            allow_data_ptr = get_proxy_mode() is None
            src_span = _tensor_byte_span(source, allow_data_ptr=allow_data_ptr)
            overlaps = any(
                source.numel()
                and output.numel()
                and source.device == output.device
                and _spans_overlap(src_span, _tensor_byte_span(output, allow_data_ptr=allow_data_ptr))
                for output in targets
            )
        else:
            overlaps = source.numel() > 0 and any(
                output.numel() > 0 and source.device == output.device for output in targets
            )
        # Explicit workspace views may overlap probability inputs. Preserve the
        # functional snapshot before the corresponding destination is written.
        self._snapshot = source.new_empty(source.shape) if overlaps else None
        if overlaps:
            with torch.inference_mode(False):
                self._staged_marker = source.new_zeros(
                    (1,), dtype=torch.int64, device="meta" if source.is_meta else "cpu"
                )
        else:
            self._staged_marker = None
        self.prepared = False
        self._prepared_limit_offset = None
        self._prepared_operands = None

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, value):
        self._source = value
        marker = getattr(self, "_staged_marker", None)
        if value is None:
            self._released = True
            self._snapshot = None
            self._staged_marker = None
            self._workspace_outputs = ()
            self._prepared_operands = None
            if getattr(self, "kernel", None) is not None:
                self.kernel.args = ()
        _clear_staged_span(getattr(self, "_stage_token", None))
        _reset_staged_marker(marker)

    @property
    def snapshot(self):
        return self._snapshot

    @snapshot.setter
    def snapshot(self, value):
        if value is None:
            marker = getattr(self, "_staged_marker", None)
            self._snapshot = None
            self._staged_marker = None
            self._released = True
            self._workspace_outputs = ()
            self._prepared_operands = None
            if getattr(self, "kernel", None) is not None:
                self.kernel.args = ()
            _clear_staged_span(getattr(self, "_stage_token", None))
            _reset_staged_marker(marker)
            return
        if value is not self._snapshot:
            raise ValueError("PreparedProbabilityMask.snapshot is managed internally and can only be cleared to None")

    def _device_spec(self) -> tuple[str, int]:
        return self._device.type, -1 if self._device.index is None else self._device.index

    def _check_workspace_outputs_disjoint(self) -> None:
        if self.snapshot is not None or self.source is None:
            return
        batch, columns, vocab = self._shape
        device_type, device_index = self._device_spec()
        outputs = list(self._workspace_outputs)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            _guard_workspace(
                self.source,
                outputs,
                batch,
                columns,
                vocab,
                device_type,
                device_index,
            )
            return
        _validate_workspace_disjoint(
            self.source,
            outputs,
            batch,
            columns,
            vocab,
            device_type,
            device_index,
        )

    def _stage_conflict_outputs(self) -> list[torch.Tensor]:
        outputs = list(self._workspace_outputs)
        if self.destination is not None and not any(output is self.destination for output in outputs):
            outputs.append(self.destination)
        return outputs

    def _check_bound_identities(self) -> None:
        if (self.limits is not None) != self._limited:
            raise RuntimeError("bound probability mask operands changed after prepare(); call prepare() again")
        if self._prepared_operands is None:
            raise RuntimeError("bound probability mask buffers are unavailable; call prepare() or run_disjoint()")
        p_src, p_dst, p_valid, p_limits, p_dummy, p_snap = self._prepared_operands
        if (
            self.source is not p_src
            or self.destination is not p_dst
            or self.valid is not p_valid
            or self.limits is not p_limits
            or self.dummy is not p_dummy
            or self.snapshot is not p_snap
        ):
            raise RuntimeError("bound probability mask operands changed after prepare(); call prepare() again")
        if self.kernel is None or not self.kernel.args:
            return
        eff_src, dst, valid, lim_arg, dummy = self.kernel.args
        expected_eff = self.source if self.snapshot is None else self.snapshot
        expected_lim = self.valid if self.limits is None else self.limits
        if (
            eff_src is not expected_eff
            or dst is not self.destination
            or valid is not self.valid
            or lim_arg is not expected_lim
            or dummy is not self.dummy
        ):
            raise RuntimeError("bound probability mask operands changed after prepare(); call prepare() again")

    def prepare(self):
        self.prepared = False
        self.kernel = None
        self._prepared_limit_offset = None
        self._prepared_operands = None
        _clear_staged_span(self._stage_token)
        _reset_staged_marker(self._staged_marker)
        self._stage_token = next(_STAGE_TOKEN_COUNTER)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            raise RuntimeError("PreparedProbabilityMask.prepare() must run eagerly outside tracing or compilation")
        if self._released or self.source is None or self.destination is None or self.valid is None or self.dummy is None:
            raise RuntimeError("bound probability mask buffers are unavailable for prepare()")
        effective_source = self.source if self.snapshot is None else self.snapshot
        batch, columns, vocab = _validate_mask_operands(
            effective_source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            limit_offset=self.limit_offset,
            expected_shape=self._shape,
            expected_limited=self._limited,
            expected_limits_dtype=self._limits_dtype,
            expected_device=self._device,
            require_source_disjoint=True,
        )
        if self.snapshot is not None:
            device_type, device_index = self._device_spec()
            _validate_stage_operands(
                self.source,
                self.snapshot,
                self.valid,
                self.limits,
                self.dummy,
                self._stage_conflict_outputs(),
                batch,
                columns,
                vocab,
                device_type,
                device_index,
            )
        else:
            self._check_workspace_outputs_disjoint()
        if not batch or not columns:
            self._prepared_limit_offset = self.limit_offset
            self._prepared_operands = (
                self.source,
                self.destination,
                self.valid,
                self.limits,
                self.dummy,
                self.snapshot,
            )
            self.prepared = True
            return
        if not self.source.is_cuda:
            raise ValueError("probability masking requires CUDA tensors")
        args = (
            effective_source,
            self.destination,
            self.valid,
            self.valid if self.limits is None else self.limits,
            self.dummy,
        )
        with _launch_device_context(*args):
            self.kernel = prepare_triton(
                _mask_probabilities,
                args,
                (batch * columns, triton.cdiv(vocab, _MASK_BLOCK), 1),
                COLUMNS=columns,
                VOCAB=vocab,
                LIMITED=self._limited,
                LIMIT_OFFSET=self.limit_offset,
                BLOCK=_MASK_BLOCK,
                num_warps=8,
            )
        self._prepared_limit_offset = self.limit_offset
        self._prepared_operands = (
            self.source,
            self.destination,
            self.valid,
            self.limits,
            self.dummy,
            self.snapshot,
        )
        self.prepared = True

    def stage(self):
        traced = torch.compiler.is_compiling() or get_proxy_mode() is not None
        if self.snapshot is not None and not traced:
            _clear_staged_span(self._stage_token, self.snapshot, invalidate_overlapping=True)
            _reset_staged_marker(self._staged_marker)
        if self._released or self.source is None:
            raise RuntimeError("bound probability mask source is unavailable for stage()")
        if self.prepared:
            self._check_bound_identities()
        if self.snapshot is not None:
            batch, columns, vocab = self._shape
            device_type, device_index = self._device_spec()
            stage_outputs = self._stage_conflict_outputs()
            if traced:
                _guard_stage(
                    self.source,
                    self.snapshot,
                    self.valid,
                    self.limits,
                    self.dummy,
                    stage_outputs,
                    batch,
                    columns,
                    vocab,
                    device_type,
                    device_index,
                    self._stage_token,
                )
                with torch.no_grad():
                    _copy_snapshot(self.source, self.snapshot)
                if self._staged_marker is not None:
                    self._staged_marker.add_(1)
                _mark_staged(self.snapshot, self._staged_marker, self._stage_token)
            else:
                snap_span = _validate_stage_operands(
                    self.source,
                    self.snapshot,
                    self.valid,
                    self.limits,
                    self.dummy,
                    stage_outputs,
                    batch,
                    columns,
                    vocab,
                    device_type,
                    device_index,
                )
                _begin_staged_span(self._stage_token, self.snapshot, snap_span)
                try:
                    with torch.no_grad():
                        self.snapshot.copy_(self.source)
                    if (
                        self._staged_marker is not None
                        and not self._staged_marker.is_meta
                        and not is_fake(self._staged_marker)
                    ):
                        self._staged_marker.add_(1)
                except Exception:
                    _clear_staged_span(self._stage_token, self.snapshot, invalidate_overlapping=True)
                    _reset_staged_marker(self._staged_marker)
                    raise
                snap_inner, _ = _unwrap_tensor(self.snapshot)
                _commit_staged_span(
                    self._stage_token,
                    self.snapshot,
                    self._staged_marker,
                    fail_on_missing_pending=not snap_inner.is_meta and not is_fake(snap_inner),
                    fallback_span=snap_span,
                )
        else:
            self._check_workspace_outputs_disjoint()

    def _limits_dtype_bits(self) -> int:
        if self._limits_dtype == torch.int64:
            return 64
        if self._limits_dtype == torch.int32:
            return 32
        return 0

    def __call__(self):
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if type(self.limit_offset) is not int or self.limit_offset != self._prepared_limit_offset:
            raise RuntimeError("probability mask limit_offset changed after prepare(); call prepare() again")
        if self._released or self.source is None or self.destination is None or self.valid is None or self.dummy is None:
            raise RuntimeError("bound probability mask buffers are unavailable; use run_disjoint()")
        if self.kernel is not None and not self.kernel.args:
            raise RuntimeError("bound probability mask buffers are unavailable; use run_disjoint()")
        self._check_bound_identities()
        if self.kernel is not None:
            eff_src, dst, valid, lim_arg, dummy = self.kernel.args
            limits = lim_arg if self._limited else None
        else:
            eff_src = self.source if self.snapshot is None else self.snapshot
            dst, valid, limits, dummy = self.destination, self.valid, self.limits, self.dummy
        traced = torch.compiler.is_compiling() or get_proxy_mode() is not None
        batch, columns, vocab = self._shape
        device_type, device_index = self._device_spec()
        require_staged = self.snapshot is not None
        stage_token = self._stage_token
        staged_marker = self._staged_marker if require_staged else None
        if traced:
            _guard_storage(
                eff_src,
                dst,
                valid,
                limits,
                dummy,
                list(self._workspace_outputs),
                batch,
                columns,
                vocab,
                self._limited,
                self._limits_dtype_bits(),
                device_type,
                device_index,
                require_staged,
                stage_token,
                staged_marker,
            )
        else:
            _validate_mask_operands(
                eff_src,
                dst,
                valid,
                limits,
                dummy,
                limit_offset=self.limit_offset,
                expected_shape=self._shape,
                expected_limited=self._limited,
                expected_limits_dtype=self._limits_dtype,
                expected_device=self._device,
                require_source_disjoint=True,
            )
            _validate_runtime_storage(
                eff_src,
                dst,
                valid,
                limits,
                dummy,
                list(self._workspace_outputs),
                batch,
                columns,
                vocab,
                self._limited,
                self._limits_dtype_bits(),
                device_type,
                device_index,
                require_staged,
                stage_token,
                staged_marker,
            )
        try:
            if self.kernel is not None:
                with _launch_device_context(*self.kernel.args):
                    self.kernel()
        finally:
            if not traced:
                _invalidate_overlapping_staged(_tensor_byte_span(dst, allow_data_ptr=True))
        if traced:
            _track_dest_provenance(dst, stage_token)

    def run_disjoint(self, source, destination, valid, limits, dummy):
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if type(self.limit_offset) is not int or self.limit_offset != self._prepared_limit_offset:
            raise RuntimeError("probability mask limit_offset changed after prepare(); call prepare() again")
        _validate_mask_operands(
            source,
            destination,
            valid,
            limits,
            dummy,
            limit_offset=self.limit_offset,
            expected_shape=self._shape,
            expected_limited=self._limited,
            expected_limits_dtype=self._limits_dtype,
            expected_device=self._device,
            require_source_disjoint=True,
        )
        traced = torch.compiler.is_compiling() or get_proxy_mode() is not None
        if traced:
            batch, columns, vocab = self._shape
            device_type, device_index = self._device_spec()
            _guard_storage(
                source,
                destination,
                valid,
                limits,
                dummy,
                [],
                batch,
                columns,
                vocab,
                self._limited,
                self._limits_dtype_bits(),
                device_type,
                device_index,
                False,
                self._stage_token,
                None,
            )
        else:
            _invalidate_overlapping_staged(_tensor_byte_span(destination, allow_data_ptr=True))
        try:
            if self.kernel is not None:
                args = (source, destination, valid, valid if limits is None else limits, dummy)
                with _launch_device_context(*args):
                    launch_triton(
                        self.kernel.kernel,
                        self.kernel.compiled,
                        args,
                        self.kernel.grid,
                        **self.kernel.options,
                    )
        finally:
            if not traced:
                _invalidate_overlapping_staged(_tensor_byte_span(destination, allow_data_ptr=True))
        if traced:
            _track_dest_provenance(destination, self._stage_token)
