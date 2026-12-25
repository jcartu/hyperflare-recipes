# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared masked stores into caller-owned verification probability buffers."""

from __future__ import annotations

import contextlib
import itertools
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

try:
    from cuda.bindings import driver as _CUDA_DRIVER
except Exception:
    _CUDA_DRIVER = None

_MASK_BLOCK = 4096
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_Y = 65535
_MIN_LIMIT_OFFSET = -(1 << 31)
_MAX_LIMIT_OFFSET = (1 << 31) - 1

_VALIDATE_EXECUTE = 0
_VALIDATE_STAGE_SNAPSHOT = 1
_VALIDATE_STAGE_WORKSPACE = 2
_VALIDATE_EXECUTE_STAGED = 3
_VALIDATE_MARK_STAGED = 4
_VALIDATE_REVOKE_STAGED = 5

_STAGE_HANDLE_COUNTER = itertools.count(1)
_STAGED_LOCK = threading.RLock()
_OWNER_REFS: dict[int, weakref.ref] = {}
_STAGED_BY_OWNER: dict[
    int,
    tuple[
        torch.device,
        tuple[tuple[int, int, int], tuple[int, int] | None],
        tuple[str, tuple[int, int] | None],
    ],
] = {}
_STAGED_FINALIZERS: dict[int, weakref.finalize] = {}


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


def _is_traced() -> bool:
    return torch.compiler.is_compiling() or get_proxy_mode() is not None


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


def _launch_device_context(*values: torch.Tensor):
    if not values or not values[0].is_cuda or _is_traced():
        return contextlib.nullcontext()
    unwrapped = tuple(_unwrap_tensor(value)[0] for value in values)
    if detect_fake_mode(unwrapped) is not None or any(is_fake(value) for value in unwrapped):
        return contextlib.nullcontext()
    return torch.cuda.device(values[0].device)


def _current_stage_state(tensor: torch.Tensor) -> tuple[str, tuple[int, int] | None] | None:
    """Return a tagged staging token distinguishing eager execution from an active CUDA graph capture."""
    inner, _ = _unwrap_tensor(tensor)
    if not inner.is_cuda or inner.is_meta or is_fake(inner):
        return ("eager", None)
    device = inner.device
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            return ("eager", None)
        if _CUDA_DRIVER is None:
            return None
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        try:
            info = _CUDA_DRIVER.cuStreamGetCaptureInfo(stream_ptr)
        except Exception:
            return None
        err, status, capture_id = info[0], info[1], info[2]
        if (
            err == _CUDA_DRIVER.CUresult.CUDA_SUCCESS
            and status == _CUDA_DRIVER.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            and int(capture_id) != 0
        ):
            return ("capture", (dev_idx, int(capture_id)))
        return None


def _spans_same_region(first, second) -> bool:
    s0, a0 = first
    s1, a1 = second
    if a0 is not None and a1 is not None:
        return a0 == a1
    return s0 == s1


def _evict_owner_locked(owner_handle: int) -> None:
    _STAGED_BY_OWNER.pop(owner_handle, None)
    fin = _STAGED_FINALIZERS.pop(owner_handle, None)
    if fin is not None and fin.alive:
        fin.detach()


def _evict_owner(owner_handle: int) -> None:
    if owner_handle <= 0:
        return
    with _STAGED_LOCK:
        _evict_owner_locked(owner_handle)


def _retire_owner(owner_handle: int) -> None:
    if owner_handle <= 0:
        return
    with _STAGED_LOCK:
        _evict_owner_locked(owner_handle)
        _OWNER_REFS.pop(owner_handle, None)


def _owner_state_invalid(owner: PreparedProbabilityMask, rec_device: torch.device, rec_span) -> bool:
    """Return True if a staged owner's live tensors no longer match its recorded snapshot or contract."""
    if owner._released or owner.snapshot is None or owner.source is None or owner.destination is None:
        return True
    try:
        if owner.prepared:
            if type(owner.limit_offset) is not int or owner.limit_offset != owner._prepared_limit_offset:
                return True
            owner._check_bound_identities()
        snap_inner, _ = _unwrap_tensor(owner.snapshot)
        if snap_inner.is_meta or is_fake(snap_inner):
            return False
        if snap_inner.device != rec_device:
            return True
        snap_span = _tensor_byte_span(owner.snapshot, allow_data_ptr=True)
        if not _spans_same_region(snap_span, rec_span):
            return True
        # Validate the full execution contract (including destination-vs-control and
        # destination-vs-snapshot overlap) via the shared operand validator so live
        # revocation cannot drift from runtime execution validation.
        _validate_mask_operands(
            owner.snapshot,
            owner.destination,
            owner.valid,
            owner.limits,
            owner.dummy,
            limit_offset=owner.limit_offset,
            expected_shape=owner._shape,
            expected_limited=owner._limited,
            expected_limits_dtype=owner._limits_dtype,
            expected_device_type=owner._device_type,
            require_source_disjoint=True,
        )
        device = owner.source.device
        if device != snap_inner.device:
            return True
        src_inner = _check_runtime_tensor_hygiene(owner.source)
        if src_inner.dtype != torch.float32 or tuple(src_inner.shape) != owner._shape:
            return True
        src_span = _tensor_byte_span(owner.source, allow_data_ptr=True)
        if _spans_overlap(src_span, snap_span):
            return True
        controls = (owner.valid, owner.dummy) if owner.limits is None else (owner.valid, owner.limits, owner.dummy)
        for other in controls:
            if _spans_overlap(snap_span, _tensor_byte_span(other, allow_data_ptr=True)):
                return True
        for output in owner._stage_conflict_outputs():
            if output.numel() == 0 or output.device != device:
                continue
            if _spans_overlap(snap_span, _tensor_byte_span(output, allow_data_ptr=True)):
                return True
    except Exception:
        return True
    return False


def _evict_invalid_staged_owners() -> None:
    with _STAGED_LOCK:
        for owner_handle, (rec_device, rec_span, _state) in list(_STAGED_BY_OWNER.items()):
            owner_ref = _OWNER_REFS.get(owner_handle)
            owner = owner_ref() if owner_ref is not None else None
            if owner is None or _owner_state_invalid(owner, rec_device, rec_span):
                _evict_owner_locked(owner_handle)


def _evict_owner_from_handle(stage_handle) -> None:
    if type(stage_handle) is int:
        _evict_owner(stage_handle)
        return
    node = getattr(stage_handle, "node", None)
    if node is not None and getattr(node, "has_hint", lambda: False)():
        try:
            _evict_owner(int(node.hint))
            return
        except Exception:
            pass
    # Unbacked SymInt (e.g. aot_forward u0): inspect each staged owner's live tensors
    # in CPython and evict ONLY owners whose live snapshot/operands violate their contract,
    # leaving unrelated healthy owners authorized without specializing u0.
    _evict_invalid_staged_owners()


def _invalidate_overlapping_staged_locked(device: torch.device, span) -> None:
    if span[0][1] >= span[0][2]:
        return
    overlapping = [
        owner_handle
        for owner_handle, (rec_device, rec_span, _state) in list(_STAGED_BY_OWNER.items())
        if rec_device == device and _spans_overlap(rec_span, span)
    ]
    for owner_handle in overlapping:
        _evict_owner_locked(owner_handle)


def _record_staged_snapshot(owner_handle: int, snapshot: torch.Tensor) -> None:
    inner, _ = _unwrap_tensor(snapshot)
    if inner.is_meta or is_fake(inner) or owner_handle <= 0:
        return
    state = _current_stage_state(snapshot)
    if state is None:
        _evict_owner(owner_handle)
        return
    device = inner.device
    post_span = _tensor_byte_span(snapshot, allow_data_ptr=True)
    finalizer_storage = inner.untyped_storage()
    rec_span = post_span
    with _STAGED_LOCK:
        _evict_owner_locked(owner_handle)
        # Authorize ONLY the actually written region (post_span). If functionalization copied
        # into a distinct transient buffer whose write-back is deferred, do NOT pre-authorize
        # the original snapshot region before write-back commits. When StorageBackend wraps the
        # live snapshot at the exact same address range, anchor the finalizer to the owner's
        # snapshot storage so rebinding the compiled forward to another rank preserves it.
        owner_ref = _OWNER_REFS.get(owner_handle)
        owner = owner_ref() if owner_ref is not None else None
        if owner is not None and owner.snapshot is not None:
            owner_snap_inner, _ = _unwrap_tensor(owner.snapshot)
            if not owner_snap_inner.is_meta and not is_fake(owner_snap_inner) and owner_snap_inner.device == device:
                owner_snap_span = _tensor_byte_span(owner.snapshot, allow_data_ptr=True)
                if _spans_same_region(owner_snap_span, post_span):
                    finalizer_storage = owner_snap_inner.untyped_storage()
                    rec_span = owner_snap_span
        _invalidate_overlapping_staged_locked(device, rec_span)
        _STAGED_BY_OWNER[owner_handle] = (device, rec_span, state)
        fin_box: list[weakref.finalize | None] = [None]

        def _cleanup_owner(key: int = owner_handle, expected: list[weakref.finalize | None] = fin_box) -> None:
            with _STAGED_LOCK:
                if _STAGED_FINALIZERS.get(key) is expected[0]:
                    _evict_owner_locked(key)

        fin = weakref.finalize(finalizer_storage, _cleanup_owner)
        fin_box[0] = fin
        _STAGED_FINALIZERS[owner_handle] = fin


def _is_snapshot_staged(owner_handle: int, snapshot: torch.Tensor) -> bool:
    inner, _ = _unwrap_tensor(snapshot)
    if inner.is_meta or is_fake(inner):
        return True
    if owner_handle <= 0:
        return False
    state = _current_stage_state(snapshot)
    if state is None:
        return False
    device = inner.device
    cur_span = _tensor_byte_span(snapshot, allow_data_ptr=True)
    with _STAGED_LOCK:
        entry = _STAGED_BY_OWNER.get(owner_handle)
        if entry is None:
            return False
        rec_device, rec_span, recorded_state = entry
        return rec_device == device and recorded_state == state and _spans_same_region(cur_span, rec_span)


def _check_runtime_tensor_hygiene(value: torch.Tensor) -> torch.Tensor:
    if value.layout != torch.strided or value.is_nested:
        raise ValueError("probability mask operands must be strided non-nested tensors")
    if value.is_neg() or value.is_conj():
        raise ValueError("probability mask operands must not be lazy negated or conjugated views")
    inner, _ = _unwrap_tensor(value)
    if inner.is_neg() or inner.is_conj():
        raise ValueError("probability mask operands must not be lazy negated or conjugated views")
    if not inner.is_contiguous():
        raise ValueError("probability mask operands must be contiguous")
    return inner


def _validate_control_operands(
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    *,
    device: torch.device,
    batch: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
) -> tuple[torch.Tensor, ...]:
    if valid is None or dummy is None:
        raise ValueError("probability mask valid and dummy operands are required")
    controls: tuple[torch.Tensor, ...] = (valid, dummy) if limits is None else (valid, limits, dummy)
    if any(value.device != device for value in controls):
        raise ValueError("probability mask operands must share one device")
    for value in controls:
        _check_runtime_tensor_hygiene(value)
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
    return controls


def _validate_runtime_mask(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    stage_mode: int,
    stage_handle: int,
) -> None:
    expected_shape = (batch, columns, vocab)
    if stage_mode == _VALIDATE_REVOKE_STAGED:
        _evict_owner_from_handle(stage_handle)
        return
    device = source.device
    if stage_mode == _VALIDATE_STAGE_SNAPSHOT:
        snap_inner, _ = _unwrap_tensor(destination)
        if not snap_inner.is_meta and not is_fake(snap_inner):
            _evict_owner(stage_handle)
    if device.type != device_type:
        if stage_mode == _VALIDATE_EXECUTE_STAGED:
            src_inner_dev, _ = _unwrap_tensor(source)
            if not src_inner_dev.is_meta and not is_fake(src_inner_dev):
                _evict_owner(stage_handle)
        raise ValueError(f"probability mask operands must reside on device type {device_type}, got {device}")

    if stage_mode == _VALIDATE_MARK_STAGED:
        _record_staged_snapshot(stage_handle, destination)
        return

    if stage_mode == _VALIDATE_STAGE_WORKSPACE:
        inner_src = _check_runtime_tensor_hygiene(source)
        if inner_src.dtype != torch.float32 or tuple(inner_src.shape) != expected_shape:
            raise ValueError(f"probability mask source must be contiguous float32 with shape {expected_shape}")
        src_span = _tensor_byte_span(source, allow_data_ptr=True)
        for output in outputs:
            if output.numel() == 0 or output.device != device:
                continue
            if _spans_overlap(src_span, _tensor_byte_span(output, allow_data_ptr=True)):
                raise ValueError("probability mask source overlaps workspace output without snapshot")
        return

    if stage_mode == _VALIDATE_STAGE_SNAPSHOT:
        snapshot = destination
        if snapshot.device != device:
            raise ValueError("probability mask source and snapshot must share one device")
        for name, value in (("source", source), ("snapshot", snapshot)):
            inner = _check_runtime_tensor_hygiene(value)
            if inner.dtype != torch.float32 or tuple(inner.shape) != expected_shape:
                raise ValueError(
                    f"probability mask {name} must be contiguous float32 with shape {expected_shape}, "
                    f"got {inner.dtype} {tuple(inner.shape)}"
                )
        controls = _validate_control_operands(
            valid,
            limits,
            dummy,
            device=device,
            batch=batch,
            vocab=vocab,
            limited=limited,
            limits_dtype_bits=limits_dtype_bits,
        )
        src_span = _tensor_byte_span(source, allow_data_ptr=True)
        snap_span = _tensor_byte_span(snapshot, allow_data_ptr=True)
        if _spans_overlap(src_span, snap_span):
            raise ValueError("probability mask snapshot must not overlap source")
        for other in controls:
            if _spans_overlap(snap_span, _tensor_byte_span(other, allow_data_ptr=True)):
                raise ValueError("probability mask snapshot must not overlap control operands")
        for output in outputs:
            if output.numel() == 0 or output.device != device:
                continue
            if _spans_overlap(snap_span, _tensor_byte_span(output, allow_data_ptr=True)):
                raise ValueError("probability mask snapshot must not overlap workspace outputs")
        snap_inner, _ = _unwrap_tensor(snapshot)
        if not snap_inner.is_meta and not is_fake(snap_inner):
            with _STAGED_LOCK:
                _invalidate_overlapping_staged_locked(device, snap_span)
        return

    src_inner_exec, _ = _unwrap_tensor(source)
    revoke_exec_on_error = (
        stage_mode == _VALIDATE_EXECUTE_STAGED
        and not src_inner_exec.is_meta
        and not is_fake(src_inner_exec)
    )
    try:
        if destination.device != device:
            raise ValueError("probability mask operands must share one device")
        for value in (source, destination):
            _check_runtime_tensor_hygiene(value)
        if source.dtype != torch.float32 or tuple(source.shape) != expected_shape:
            raise ValueError(f"probability mask source must have shape {expected_shape}, got {tuple(source.shape)}")
        if destination.dtype != torch.float32 or tuple(destination.shape) != expected_shape:
            raise ValueError(f"probability mask destination must be contiguous float32 with shape {expected_shape}")
        controls = _validate_control_operands(
            valid,
            limits,
            dummy,
            device=device,
            batch=batch,
            vocab=vocab,
            limited=limited,
            limits_dtype_bits=limits_dtype_bits,
        )
        src_span = _tensor_byte_span(source, allow_data_ptr=True)
        dst_span = _tensor_byte_span(destination, allow_data_ptr=True)
        for other in (source, *controls):
            other_span = src_span if other is source else _tensor_byte_span(other, allow_data_ptr=True)
            if _spans_overlap(dst_span, other_span):
                raise ValueError("probability mask destination must not overlap read operands")
        for output in outputs:
            if output.numel() == 0 or output.device != device:
                continue
            if _spans_overlap(src_span, _tensor_byte_span(output, allow_data_ptr=True)):
                raise ValueError(
                    "probability mask snapshot must not overlap workspace outputs"
                    if stage_mode == _VALIDATE_EXECUTE_STAGED
                    else "probability mask source overlaps workspace output without snapshot"
                )
        if stage_mode == _VALIDATE_EXECUTE_STAGED:
            for other in controls:
                if _spans_overlap(src_span, _tensor_byte_span(other, allow_data_ptr=True)):
                    raise ValueError("probability mask snapshot must not overlap control operands")
            if not _is_snapshot_staged(stage_handle, source):
                raise RuntimeError("overlapping probability mask requires stage() before execution")
    except Exception:
        if revoke_exec_on_error:
            _evict_owner(stage_handle)
        raise
    with _STAGED_LOCK:
        _invalidate_overlapping_staged_locked(device, dst_span)


@torch.library.custom_op("flare::probability_mask_validate", mutates_args=())
def _validate_compiled_mask(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    stage_mode: int,
    stage_handle: int,
) -> None:
    _validate_runtime_mask(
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
        stage_mode,
        stage_handle,
    )


@_validate_compiled_mask.register_fake
def _fake_validate_compiled_mask(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    stage_mode: int,
    stage_handle: int,
) -> None:
    if stage_mode == _VALIDATE_MARK_STAGED:
        return
    if stage_mode == _VALIDATE_REVOKE_STAGED:
        _evict_owner_from_handle(stage_handle)
        return
    try:
        _validate_runtime_mask(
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
            stage_mode,
            stage_handle,
        )
    except Exception:
        if stage_mode in (_VALIDATE_STAGE_SNAPSHOT, _VALIDATE_EXECUTE_STAGED):
            _evict_owner_from_handle(stage_handle)
        raise


_validate_compiled_mask.register_effect(torch.library.EffectType.ORDERED)


def _reject_neg_or_conj_validate(
    source: torch.Tensor,
    destination: torch.Tensor,
    valid: torch.Tensor | None,
    limits: torch.Tensor | None,
    dummy: torch.Tensor | None,
    outputs: list[torch.Tensor],
    batch: int,
    columns: int,
    vocab: int,
    limited: bool,
    limits_dtype_bits: int,
    device_type: str,
    stage_mode: int,
    stage_handle: int,
) -> None:
    if stage_mode in (_VALIDATE_STAGE_SNAPSHOT, _VALIDATE_EXECUTE_STAGED, _VALIDATE_REVOKE_STAGED):
        _evict_owner_from_handle(stage_handle)
    raise ValueError("probability mask operands must not be lazy negated or conjugated views")


torch.library.impl("flare::probability_mask_validate", "Negative")(_reject_neg_or_conj_validate)
torch.library.impl("flare::probability_mask_validate", "Conjugate")(_reject_neg_or_conj_validate)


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
    expected_device_type: str | None = None,
    require_source_disjoint: bool = False,
) -> tuple[int, int, int]:
    if type(limit_offset) is not int or not (_MIN_LIMIT_OFFSET <= limit_offset <= _MAX_LIMIT_OFFSET):
        raise ValueError(f"limit_offset must be an int within int32 range, got {limit_offset!r}")
    operands = (source, destination, valid, dummy) if limits is None else (source, destination, valid, limits, dummy)
    _check_tensor_types(operands)
    device = source.device
    if expected_device_type is not None and device.type != expected_device_type:
        raise ValueError(f"probability mask operands must reside on device type {expected_device_type}, got {device}")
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
        # Named *handle so ignition.preparation.aot treats it as a dynamic SymInt
        # input across distinct instances and multi-rank ForwardCache restores.
        # _owner_id holds the same integer strictly for exception-path revocation
        # and is never read on happy tracing paths (avoiding instance guards).
        self._stage_handle = next(_STAGE_HANDLE_COUNTER)
        self._owner_id = self._stage_handle
        with _STAGED_LOCK:
            _OWNER_REFS[self._stage_handle] = weakref.ref(self)
        self._owner_finalizer = weakref.finalize(self, _retire_owner, self._stage_handle)
        self._proxy_stage_mode = None
        self.source, self.destination = source, destination
        self.valid, self.limits, self.dummy = valid, limits, dummy
        self.limit_offset = limit_offset
        self._shape = (batch, columns, vocab)
        self._device_type = source.device.type
        self._limited = limits is not None
        self._limits_dtype = None if limits is None else limits.dtype
        self.kernel = None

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
        self.prepared = False
        self._prepared_limit_offset = None
        self._prepared_operands = None

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, value):
        self._source = value
        _evict_owner(getattr(self, "_stage_handle", 0))
        self._proxy_stage_mode = None
        if value is None:
            self._released = True
            self._snapshot = None
            self._workspace_outputs = ()
            self._prepared_operands = None
            if getattr(self, "kernel", None) is not None:
                self.kernel.args = ()

    @property
    def snapshot(self):
        return self._snapshot

    @snapshot.setter
    def snapshot(self, value):
        if value is None:
            _evict_owner(getattr(self, "_stage_handle", 0))
            self._snapshot = None
            self._proxy_stage_mode = None
            self._released = True
            self._workspace_outputs = ()
            self._prepared_operands = None
            if getattr(self, "kernel", None) is not None:
                self.kernel.args = ()
            return
        if value is not self._snapshot:
            raise ValueError("PreparedProbabilityMask.snapshot is managed internally and can only be cleared to None")

    def _limits_dtype_bits(self) -> int:
        if self._limits_dtype == torch.int64:
            return 64
        if self._limits_dtype == torch.int32:
            return 32
        return 0

    def _stage_conflict_outputs(self) -> tuple[torch.Tensor, ...]:
        if self.destination is None or any(output is self.destination for output in self._workspace_outputs):
            return self._workspace_outputs
        return (*self._workspace_outputs, self.destination)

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
        _evict_owner(self._stage_handle)
        self._proxy_stage_mode = None
        if _is_traced():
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
            expected_device_type=self._device_type,
            require_source_disjoint=True,
        )
        if self.snapshot is not None:
            _validate_runtime_mask(
                self.source,
                self.snapshot,
                self.valid,
                self.limits,
                self.dummy,
                list(self._stage_conflict_outputs()),
                batch,
                columns,
                vocab,
                self._limited,
                self._limits_dtype_bits(),
                self._device_type,
                _VALIDATE_STAGE_SNAPSHOT,
                self._stage_handle,
            )
        else:
            _validate_runtime_mask(
                self.source,
                self.source,
                None,
                None,
                None,
                list(self._workspace_outputs),
                batch,
                columns,
                vocab,
                False,
                0,
                self._device_type,
                _VALIDATE_STAGE_WORKSPACE,
                0,
            )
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

    def _revoke_staged_on_error(self) -> None:
        if self.snapshot is None:
            return
        if not torch.compiler.is_compiling():
            self._proxy_stage_mode = None
            _evict_owner(self._owner_id)
            return
        ref_src = self._prepared_operands[0] if self._prepared_operands is not None else self.source
        ref_snap = self._prepared_operands[5] if self._prepared_operands is not None else self.snapshot
        if isinstance(ref_src, torch.Tensor) and isinstance(ref_snap, torch.Tensor):
            _validate_compiled_mask(
                ref_src,
                ref_snap,
                None,
                None,
                None,
                [],
                self._shape[0],
                self._shape[1],
                self._shape[2],
                False,
                0,
                self._device_type,
                _VALIDATE_REVOKE_STAGED,
                self._owner_id,
            )

    def _precheck_traced_operands(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        valid: torch.Tensor | None,
        limits: torch.Tensor | None,
        dummy: torch.Tensor | None,
        *,
        first_name: str,
        second_name: str,
    ) -> None:
        batch, columns, vocab = self._shape
        expected_shape = (batch, columns, vocab)
        if first.device.type != self._device_type:
            raise ValueError(
                f"probability mask operands must reside on device type {self._device_type}, got {first.device}"
            )
        if second.device != first.device:
            raise ValueError("probability mask operands must share one device")
        for name, value in ((first_name, first), (second_name, second)):
            if value.layout != torch.strided or value.is_nested:
                raise ValueError("probability mask operands must be strided non-nested tensors")
            if not value.is_contiguous():
                raise ValueError("probability mask operands must be contiguous")
            if value.dtype != torch.float32 or tuple(value.shape) != expected_shape:
                raise ValueError(
                    f"probability mask {name} must be contiguous float32 with shape {expected_shape}, "
                    f"got {value.dtype} {tuple(value.shape)}"
                )
        if valid is None or dummy is None:
            raise ValueError("probability mask valid and dummy operands are required")
        controls: tuple[torch.Tensor, ...] = (valid, dummy) if limits is None else (valid, limits, dummy)
        for value in controls:
            if value.device != first.device:
                raise ValueError("probability mask operands must share one device")
            if value.layout != torch.strided or value.is_nested:
                raise ValueError("probability mask operands must be strided non-nested tensors")
            if not value.is_contiguous():
                raise ValueError("probability mask operands must be contiguous")
        if valid.dtype != torch.bool or tuple(valid.shape) != (batch,):
            raise ValueError(f"probability mask valid must be contiguous bool with shape ({batch},)")
        if dummy.dtype != torch.float32 or tuple(dummy.shape) != (vocab,):
            raise ValueError(f"probability mask dummy must be contiguous float32 with shape ({vocab},)")
        if (limits is not None) != self._limited:
            raise ValueError("probability mask limits presence must match the prepared contract")
        if limits is not None:
            expected_limits_dtype = torch.int64 if self._limits_dtype_bits() == 64 else torch.int32
            if limits.dtype != expected_limits_dtype or tuple(limits.shape) != (batch,):
                raise ValueError(
                    f"probability mask limits dtype {limits.dtype} and shape {tuple(limits.shape)} "
                    f"must match prepared {expected_limits_dtype} with shape ({batch},)"
                )

    def stage(self):
        traced = _is_traced()
        if not torch.compiler.is_compiling():
            self._proxy_stage_mode = None
        if not traced and self.snapshot is not None:
            _evict_owner(self._stage_handle)
        if self._released or self.source is None:
            raise RuntimeError("bound probability mask source is unavailable for stage()")
        if self.prepared:
            try:
                self._check_bound_identities()
            except Exception:
                self._revoke_staged_on_error()
                raise
        batch, columns, vocab = self._shape
        if traced:
            if self.snapshot is not None:
                try:
                    self._precheck_traced_operands(
                        self.source,
                        self.snapshot,
                        self.valid,
                        self.limits,
                        self.dummy,
                        first_name="source",
                        second_name="snapshot",
                    )
                except Exception:
                    self._revoke_staged_on_error()
                    raise
                _validate_compiled_mask(
                    self.source,
                    self.snapshot,
                    self.valid,
                    self.limits,
                    self.dummy,
                    list(self._stage_conflict_outputs()),
                    batch,
                    columns,
                    vocab,
                    self._limited,
                    self._limits_dtype_bits(),
                    self._device_type,
                    _VALIDATE_STAGE_SNAPSHOT,
                    self._stage_handle,
                )
                with torch.no_grad():
                    self.snapshot.copy_(self.source)
                _validate_compiled_mask(
                    self.source,
                    self.snapshot,
                    None,
                    None,
                    None,
                    [],
                    batch,
                    columns,
                    vocab,
                    self._limited,
                    self._limits_dtype_bits(),
                    self._device_type,
                    _VALIDATE_MARK_STAGED,
                    self._stage_handle,
                )
                if not torch.compiler.is_compiling():
                    self._proxy_stage_mode = get_proxy_mode()
            else:
                _validate_compiled_mask(
                    self.source,
                    self.source,
                    None,
                    None,
                    None,
                    list(self._workspace_outputs),
                    batch,
                    columns,
                    vocab,
                    False,
                    0,
                    self._device_type,
                    _VALIDATE_STAGE_WORKSPACE,
                    0,
                )
            return
        if self.snapshot is not None:
            _evict_owner(self._stage_handle)
            _validate_runtime_mask(
                self.source,
                self.snapshot,
                self.valid,
                self.limits,
                self.dummy,
                list(self._stage_conflict_outputs()),
                batch,
                columns,
                vocab,
                self._limited,
                self._limits_dtype_bits(),
                self._device_type,
                _VALIDATE_STAGE_SNAPSHOT,
                self._stage_handle,
            )
            with _launch_device_context(self.source, self.snapshot), torch.no_grad():
                self.snapshot.copy_(self.source)
            _record_staged_snapshot(self._stage_handle, self.snapshot)
        else:
            _validate_runtime_mask(
                self.source,
                self.source,
                None,
                None,
                None,
                list(self._workspace_outputs),
                batch,
                columns,
                vocab,
                False,
                0,
                self._device_type,
                _VALIDATE_STAGE_WORKSPACE,
                0,
            )

    def __call__(self):
        try:
            if not self.prepared:
                raise RuntimeError("probability masking requires prepare() before capture")
            if type(self.limit_offset) is not int or self.limit_offset != self._prepared_limit_offset:
                raise RuntimeError("probability mask limit_offset changed after prepare(); call prepare() again")
            if (
                self._released
                or self.source is None
                or self.destination is None
                or self.valid is None
                or self.dummy is None
            ):
                raise RuntimeError("bound probability mask buffers are unavailable; use run_disjoint()")
            if self.kernel is not None and not self.kernel.args:
                raise RuntimeError("bound probability mask buffers are unavailable; use run_disjoint()")
            self._check_bound_identities()
        except Exception:
            self._revoke_staged_on_error()
            raise
        if self.kernel is not None:
            eff_src, dst, valid, lim_arg, dummy = self.kernel.args
            limits = lim_arg if self._limited else None
        else:
            eff_src = self.source if self.snapshot is None else self.snapshot
            dst, valid, limits, dummy = self.destination, self.valid, self.limits, self.dummy
        batch, columns, vocab = self._shape
        exec_mode = _VALIDATE_EXECUTE_STAGED if self.snapshot is not None else _VALIDATE_EXECUTE
        handle = self._stage_handle if self.snapshot is not None else 0
        if _is_traced():
            if self.snapshot is not None:
                try:
                    self._precheck_traced_operands(
                        eff_src,
                        dst,
                        valid,
                        limits,
                        dummy,
                        first_name="source",
                        second_name="destination",
                    )
                except Exception:
                    self._revoke_staged_on_error()
                    raise
            if self.snapshot is not None and not torch.compiler.is_compiling():
                if self._proxy_stage_mode is not get_proxy_mode():
                    self._revoke_staged_on_error()
                    raise RuntimeError("overlapping probability mask requires stage() before execution")
                self._proxy_stage_mode = None
            _validate_compiled_mask(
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
                self._device_type,
                exec_mode,
                handle,
            )
            if self.kernel is not None:
                self.kernel()
            return
        try:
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
                expected_device_type=self._device_type,
                require_source_disjoint=True,
            )
            _validate_runtime_mask(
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
                self._device_type,
                exec_mode,
                handle,
            )
        except Exception:
            if self.snapshot is not None:
                eff_inner, _ = _unwrap_tensor(eff_src)
                if not eff_inner.is_meta and not is_fake(eff_inner):
                    _evict_owner(handle)
            raise
        if self.kernel is not None:
            with _launch_device_context(*self.kernel.args):
                self.kernel()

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
            expected_device_type=self._device_type,
            require_source_disjoint=True,
        )
        if _is_traced():
            batch, columns, vocab = self._shape
            _validate_compiled_mask(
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
                self._device_type,
                _VALIDATE_EXECUTE,
                0,
            )
        else:
            with _STAGED_LOCK:
                _invalidate_overlapping_staged_locked(
                    destination.device,
                    _tensor_byte_span(destination, allow_data_ptr=True),
                )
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
