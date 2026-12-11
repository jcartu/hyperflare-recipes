# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared export-disposable scratch zeroing and poisoning verification for captured graph catalogs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields, is_dataclass
import struct
import time
from typing import Any

import torch

_UINT64_LIMIT = 1 << 64
_ALLOC_STAT_KEYS: tuple[str, ...] = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
)


def _validate_uint64(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value < _UINT64_LIMIT:
        raise ValueError(f"{name} must be an unsigned 64-bit integer, got {value!r}")
    return value


def _validate_fill_byte(fill_byte: Any) -> int:
    if type(fill_byte) is not int or not 0 <= fill_byte <= 0xFF:
        raise ValueError(f"fill_byte must be an int in [0, 255], got {fill_byte!r}")
    return fill_byte


def _validate_range(entry: Any) -> tuple[int, int] | None:
    """Validate one `(address, size)` tuple and return `(address, end)` or `None` if `size == 0`."""
    if not isinstance(entry, tuple) or len(entry) != 2:
        raise TypeError(f"disposable range must be a 2-tuple (address, size), got {entry!r}")
    address = _validate_uint64(entry[0], "disposable range address")
    size = _validate_uint64(entry[1], "disposable range size")
    if size == 0:
        return None
    if address == 0:
        raise ValueError("non-empty disposable range must have a non-zero device address")
    end = address + size
    if end > _UINT64_LIMIT:
        raise ValueError(
            f"disposable range [0x{address:x}, 0x{address:x} + {size}) overflows uint64"
        )
    return address, end


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not intervals:
        return ()
    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple((start, end - start) for start, end in merged)


def normalize_disposable_ranges(
    ranges: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Validate, drop empty entries, sort, and coalesce overlapping or adjacent `(address, size)` ranges."""
    intervals: list[tuple[int, int]] = []
    for entry in ranges:
        validated = _validate_range(entry)
        if validated is not None:
            intervals.append(validated)
    return _merge_intervals(intervals)


def _filter_dynamic_intervals(
    intervals: list[tuple[int, int]],
    dynamic: Sequence[Any],
) -> list[tuple[int, int]]:
    dynamic_spans: list[tuple[int, int]] = []
    for region in dynamic:
        if not hasattr(region, "address") or not hasattr(region, "extent"):
            raise TypeError(
                f"CoreStorage dynamic region must expose .address and .extent, got {type(region).__name__}"
            )
        if region.extent <= 0:
            continue
        reg_start = _validate_uint64(region.address, "dynamic region address")
        reg_extent = _validate_uint64(region.extent, "dynamic region extent")
        reg_end = reg_start + reg_extent
        if reg_end > _UINT64_LIMIT:
            raise ValueError(
                f"dynamic region [0x{reg_start:x}, 0x{reg_start:x} + {reg_extent}) overflows uint64"
            )
        dynamic_spans.append((reg_start, reg_end))

    filtered: list[tuple[int, int]] = []
    for address, end in intervals:
        # Check full containment across all dynamic spans before partial overlap so outcome is
        # independent of dynamic-region ordering even on overlapping/nested synthetic lists.
        if any(reg_start <= address and end <= reg_end for reg_start, reg_end in dynamic_spans):
            continue
        for reg_start, reg_end in dynamic_spans:
            if address < reg_end and reg_start < end:
                raise ValueError(
                    f"disposable range [0x{address:x}, 0x{end:x}) partially overlaps "
                    f"dynamic region [0x{reg_start:x}, 0x{reg_end:x})"
                )
        filtered.append((address, end))
    return filtered


def collect_export_zero_ranges(
    source: Any,
    *,
    storage: Any = None,
    exclude_dynamic: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Collect and normalize export-disposable `(address, size)` ranges from a PreparedModel or range list.

    When `source` declares `export_zero_ranges` (such as a `PreparedModel`) and `exclude_dynamic=True`,
    `storage` (`CoreStorage`) is required so dynamic VMM regions with unmapped virtual tails are
    excluded before raw `cuMemsetD8` fills; pass `exclude_dynamic=False` explicitly to opt out.
    When `storage` is supplied, mirrors `ignition.preparation.runtime_core` by collecting
    `storage.graph_pool.snapshot(include_traces=False)` and `storage.unused_ranges()`, excluding
    `storage.dynamic_regions` (failing closed on partial overlap across all collected sources), and
    failing closed if `storage` lacks the required attributes.
    """
    has_export_attr = hasattr(source, "export_zero_ranges")
    if has_export_attr and exclude_dynamic and storage is None:
        raise ValueError(
            "collecting export_zero_ranges from a PreparedModel with exclude_dynamic=True requires "
            "storage=<CoreStorage> so dynamic VMM regions are excluded before raw cuMemsetD8 fills; "
            "pass storage=core_storage or explicitly opt out with exclude_dynamic=False"
        )
    raw: list[tuple[int, int]] = list(source.export_zero_ranges) if has_export_attr else list(source)

    dynamic: tuple[Any, ...] = ()
    if storage is not None:
        if not hasattr(storage, "graph_pool") or not callable(getattr(storage.graph_pool, "snapshot", None)):
            raise TypeError(
                "storage must expose graph_pool.snapshot(include_traces=False) matching CoreStorage"
            )
        if not callable(getattr(storage, "unused_ranges", None)):
            raise TypeError("storage must expose callable unused_ranges() matching CoreStorage")
        raw.extend(
            (segment["address"], segment["total_size"])
            for segment in storage.graph_pool.snapshot(include_traces=False)
        )
        raw.extend((start, end - start) for start, end in storage.unused_ranges())
        if exclude_dynamic:
            if not hasattr(storage, "dynamic_regions"):
                raise TypeError("storage must expose dynamic_regions matching CoreStorage")
            dynamic = tuple(storage.dynamic_regions)

    intervals: list[tuple[int, int]] = []
    for entry in raw:
        validated = _validate_range(entry)
        if validated is not None:
            intervals.append(validated)
    if dynamic:
        intervals = _filter_dynamic_intervals(intervals, dynamic)
    return _merge_intervals(intervals)


@dataclass(frozen=True)
class BufferRangeOverlap:
    """Overlap detected between a declared disposable range and a registered buffer."""

    buffer_name: str
    buffer_start: int
    buffer_end: int
    zero_start: int
    zero_end: int


def _collect_leaf_tensors(value: Any, *, prefix: str = "value") -> list[tuple[str, torch.Tensor]]:
    found: list[tuple[str, torch.Tensor]] = []
    if isinstance(value, torch.Tensor):
        found.append((prefix, value))
    elif isinstance(value, Mapping):
        for k, v in value.items():
            found.extend(_collect_leaf_tensors(v, prefix=f"{prefix}[{k!r}]"))
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            found.extend(_collect_leaf_tensors(getattr(value, f.name), prefix=f"{prefix}.{f.name}"))
    elif isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            found.extend(_collect_leaf_tensors(item, prefix=f"{prefix}[{idx}]"))
    elif value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        pass
    else:
        raise TypeError(
            f"snapshot_state returned unsupported container {type(value).__name__} at {prefix}; "
            "return tensors, mappings, sequences, dataclasses, or immutable scalars so disposable-range overlap can be verified"
        )
    return found


def check_disposable_ranges_disjoint_from_buffers(
    zero_ranges: Iterable[tuple[int, int]],
    buffers: Mapping[str, torch.Tensor],
    *,
    allowed_buffers: Iterable[str] = (),
) -> tuple[BufferRangeOverlap, ...]:
    """Return every overlap between `zero_ranges` and `buffers` excluding `allowed_buffers`."""
    normalized = normalize_disposable_ranges(zero_ranges)
    allowed = set(allowed_buffers)
    overlaps: list[BufferRangeOverlap] = []
    if not normalized:
        return ()
    for name, tensor in sorted(buffers.items()):
        if name in allowed:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
            continue
        if tensor.numel() == 0:
            continue
        buf_start = int(tensor.data_ptr())
        max_elem_offset = sum(
            (dim - 1) * stride
            for dim, stride in zip(tensor.shape, tensor.stride(), strict=True)
            if stride > 0
        )
        min_elem_offset = sum(
            (dim - 1) * stride
            for dim, stride in zip(tensor.shape, tensor.stride(), strict=True)
            if stride < 0
        )
        elem_size = int(tensor.element_size())
        span_start = buf_start + min_elem_offset * elem_size
        buf_end = buf_start + (max_elem_offset + 1) * elem_size
        buf_start = span_start
        for z_start, z_size in normalized:
            z_end = z_start + z_size
            if buf_start < z_end and z_start < buf_end:
                overlaps.append(
                    BufferRangeOverlap(
                        buffer_name=name,
                        buffer_start=buf_start,
                        buffer_end=buf_end,
                        zero_start=z_start,
                        zero_end=z_end,
                    )
                )
    return tuple(overlaps)


def assert_disposable_ranges_disjoint(
    zero_ranges: Iterable[tuple[int, int]],
    buffers: Mapping[str, torch.Tensor],
    *,
    allowed_buffers: Iterable[str] = (),
) -> None:
    """Raise ValueError if any export-disposable range overlaps a non-exempt registered buffer."""
    overlaps = check_disposable_ranges_disjoint_from_buffers(
        zero_ranges,
        buffers,
        allowed_buffers=allowed_buffers,
    )
    if overlaps:
        details = "; ".join(
            f"{item.buffer_name} [0x{item.buffer_start:x}, 0x{item.buffer_end:x}) "
            f"overlaps disposable [0x{item.zero_start:x}, 0x{item.zero_end:x})"
            for item in overlaps
        )
        raise ValueError(f"export_zero_ranges overlaps persistent buffer(s): {details}")


def _is_cuda_device(device: torch.device | int | str | None) -> bool:
    if device is None:
        return False
    if isinstance(device, int):
        return True
    return torch.device(device).type == "cuda"


def _resolve_device(
    device: torch.device | int | str | None,
    stream: Any = None,
) -> torch.device | int | str | None:
    if device is not None:
        return device
    if stream is not None:
        stream_device = getattr(stream, "device", None)
        if stream_device is not None:
            return stream_device
    return None


def _checked_stream_device(device: torch.device | int | str | None, stream: Any) -> torch.device | int | str | None:
    if isinstance(device, int) and device < 0:
        raise ValueError("a CUDA device ordinal must be nonnegative")
    if device is not None and not isinstance(device, int):
        selected = torch.device(device)
        if selected.type == "cuda" and selected.index is None:
            device = torch.cuda.current_device()
    if stream is None:
        return device

    def ordinal(value: torch.device | int | str) -> int:
        if isinstance(value, int):
            return value
        selected = torch.device(value)
        if selected.type != "cuda":
            raise ValueError("a CUDA stream requires a CUDA device")
        return torch.cuda.current_device() if selected.index is None else selected.index

    owner = getattr(stream, "device", None)
    if owner is None:
        if device is None:
            raise ValueError("a raw CUDA stream handle requires its owning device")
        return ordinal(device)
    index = ordinal(owner)
    if device is not None and ordinal(device) != index:
        raise ValueError("CUDA stream and device have different owners")
    return index


def _should_sync_cuda(
    device: torch.device | int | str | None,
    *,
    memset_fn: Callable[[int, int, int], None] | None = None,
    stream: Any = None,
) -> bool:
    # Explicit ownership must fence or raise, even when CUDA is unavailable.
    resolved = _resolve_device(device, stream)
    if resolved is not None:
        return _is_cuda_device(resolved)
    return stream is not None or (memset_fn is None and torch.cuda.is_available())


def _sync_cuda_if_needed(
    device: torch.device | int | str | None,
    *,
    memset_fn: Callable[[int, int, int], None] | None = None,
    stream: Any = None,
) -> None:
    if _should_sync_cuda(device, memset_fn=memset_fn, stream=stream):
        torch.cuda.synchronize(_resolve_device(device, stream))


def _read_cuda_alloc_stats(
    device: torch.device | int | str | None,
    *,
    stream: Any = None,
) -> dict[str, int]:
    if hasattr(torch.cuda, "get_allocator_backend"):
        backend = torch.cuda.get_allocator_backend()
        if backend != "native":
            raise RuntimeError(
                f"check_zero_allocations=True requires PyTorch's native CUDA allocator backend "
                f"(got {backend!r}), because non-native backends do not reliably populate allocation counters"
            )
    resolved = _resolve_device(device, stream)
    stats = torch.cuda.memory_stats(resolved)
    missing = [key for key in _ALLOC_STAT_KEYS if key not in stats]
    if missing:
        raise RuntimeError(
            f"check_zero_allocations=True requires CUDA allocator stats keys {missing}, "
            f"which are unavailable for device={resolved!r} (unsupported allocator backend?)"
        )
    return {key: int(stats[key]) for key in _ALLOC_STAT_KEYS}


def _cuda_memset_d8(
    ranges: Sequence[tuple[int, int]],
    fill_byte: int,
    *,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    sync_before: bool = True,
) -> None:
    if not ranges:
        return
    resolved = _resolve_device(device, stream)
    ctx = torch.cuda.device(resolved) if resolved is not None else nullcontext()
    with ctx:
        _cuda_memset_d8_in_context(
            ranges, fill_byte, device=resolved, stream=stream, sync_before=sync_before
        )


def _cuda_memset_d8_in_context(
    ranges: Sequence[tuple[int, int]],
    fill_byte: int,
    *,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    sync_before: bool = True,
) -> None:
    try:
        from cuda.bindings import driver as cuda_driver
    except ImportError as exc:
        raise RuntimeError(
            "cuda.bindings.driver is required for CUDA disposable-range memset"
        ) from exc

    if sync_before:
        # Drain prior work on all streams before mutating raw device pointers so baseline replays
        # and output clones on non-blocking Torch/native streams cannot race with disposable fills.
        torch.cuda.synchronize(device)

    if stream is not None:
        raw_stream = int(getattr(stream, "cuda_stream", stream))
        cu_stream = cuda_driver.CUstream(raw_stream)
        for address, size in ranges:
            (err,) = cuda_driver.cuMemsetD8Async(address, fill_byte, size, cu_stream)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemsetD8Async(0x{address:x}, 0x{fill_byte:02x}, {size}) failed: {err}"
                )
        if hasattr(stream, "synchronize"):
            stream.synchronize()
        else:
            (err,) = cuda_driver.cuStreamSynchronize(cu_stream)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuStreamSynchronize failed: {err}")
    else:
        for address, size in ranges:
            (err,) = cuda_driver.cuMemsetD8(address, fill_byte, size)
            if err != cuda_driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemsetD8(0x{address:x}, 0x{fill_byte:02x}, {size}) failed: {err}"
                )
        torch.cuda.synchronize(device)


def _sync_fill_owner(device: torch.device | int | str | None, stream: Any) -> None:
    if stream is not None:
        stream.synchronize()
    elif _is_cuda_device(device):
        torch.cuda.synchronize(device)


def _fill_normalized_ranges(
    normalized: Sequence[tuple[int, int]],
    *,
    byte_value: int,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
    sync_before: bool = True,
) -> None:
    if not normalized:
        return
    if memset_fn is not None:
        if stream is not None and not hasattr(stream, "synchronize"):
            stream = torch.cuda.ExternalStream(
                int(getattr(stream, "cuda_stream", stream)), device=_resolve_device(device, stream)
            )
        if sync_before:
            _sync_fill_owner(device, stream)
        try:
            for address, size in normalized:
                memset_fn(address, byte_value, size)
        finally:
            # A callback can enqueue a write and then raise before the batch is complete.
            _sync_fill_owner(device, stream)
    elif sync_before:
        _cuda_memset_d8(normalized, byte_value, device=device, stream=stream)
    else:
        _cuda_memset_d8(normalized, byte_value, device=device, stream=stream, sync_before=False)


def fill_disposable_ranges(
    ranges: Iterable[tuple[int, int]],
    *,
    fill_byte: int = 0,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Fill each normalized disposable range with `fill_byte`.

    A custom `memset_fn(address, byte, size)` owns submission: with a stream it must
    order its writes and prior users on that stream; with just a CUDA device it may
    use any stream on the device. The verifier drains that owner before and after
    the batch. Without either owner the callable must complete its writes on return.
    A raw stream handle requires its owning CUDA device; a stream object and an
    explicit device must identify the same GPU.
    """
    byte_value = _validate_fill_byte(fill_byte)
    normalized = normalize_disposable_ranges(ranges)
    _fill_normalized_ranges(
        normalized,
        byte_value=byte_value,
        device=_checked_stream_device(device, stream),
        stream=stream,
        memset_fn=memset_fn,
        sync_before=True,
    )
    return normalized


def zero_export_disposable_ranges(
    source: Any,
    *,
    storage: Any = None,
    exclude_dynamic: bool = True,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Zero every export-disposable range declared by `source` (and optional `storage`)."""
    normalized = collect_export_zero_ranges(source, storage=storage, exclude_dynamic=exclude_dynamic)
    return fill_disposable_ranges(
        normalized,
        fill_byte=0,
        device=device,
        stream=stream,
        memset_fn=memset_fn,
    )


def clone_output_tree(value: Any, *, to_cpu: bool = False) -> Any:
    """Deep-clone tensors inside nested output mappings, sequences, or dataclasses.

    When `to_cpu=True`, copies tensors to host memory so reference snapshots never allocate inside an
    active CUDA MemPool (such as `CoreStorage.pool`, whose free blocks appear in `unused_ranges()`).
    """
    if isinstance(value, torch.Tensor):
        detached = value.detach()
        if detached.dtype == torch.bool:
            # Reinterpret as uint8 BEFORE materializing so noncontiguous bool views never canonicalize
            # noncanonical bytes (e.g. 0xA5 vs 0x01) and to_cpu=True allocates no CUDA temporary.
            raw_u8 = detached.view(torch.uint8)
            cloned_u8 = raw_u8.to("cpu", copy=True).contiguous() if to_cpu else raw_u8.contiguous().clone()
            return cloned_u8.view(torch.bool).reshape(detached.shape)
        return detached.to("cpu", copy=True) if to_cpu else detached.clone()
    if isinstance(value, Mapping):
        return {k: clone_output_tree(v, to_cpu=to_cpu) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: clone_output_tree(getattr(value, f.name), to_cpu=to_cpu) for f in fields(value)}
    if isinstance(value, tuple):
        return tuple(clone_output_tree(item, to_cpu=to_cpu) for item in value)
    if isinstance(value, list):
        return [clone_output_tree(item, to_cpu=to_cpu) for item in value]
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    raise TypeError(
        f"clone_output_tree does not support mutable/custom container {type(value).__name__}; "
        f"return tensors, mappings, sequences, dataclasses, or immutable scalars from read_outputs/reference_fn"
    )


def _tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach()
    if detached.numel() == 0:
        return torch.empty((0,), dtype=torch.uint8, device=detached.device)
    if detached.dtype == torch.bool:
        return detached.view(torch.uint8).contiguous().reshape(-1)
    flat = detached.contiguous().reshape(-1)
    elem_bytes = flat.element_size()
    if elem_bytes == 1:
        return flat.view(torch.uint8)
    raw = flat.view(torch.uint8)
    if raw.numel() != flat.numel() * elem_bytes:
        raise RuntimeError(
            f"unexpected byte view size {raw.numel()} for {flat.numel()} elements of {flat.dtype}"
        )
    return raw


def _scalars_bit_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, float):
        return struct.pack("<d", actual) == struct.pack("<d", expected)
    if isinstance(actual, complex):
        return struct.pack("<dd", actual.real, actual.imag) == struct.pack(
            "<dd", expected.real, expected.imag
        )
    return bool(actual == expected)


def default_compare_outputs(actual: Any, expected: Any, *, context: str = "") -> None:
    """Compare two nested output trees bit-for-bit across tensors and scalar leaves."""
    if is_dataclass(actual) and not isinstance(actual, type):
        actual = {f.name: getattr(actual, f.name) for f in fields(actual)}
    if is_dataclass(expected) and not isinstance(expected, type):
        expected = {f.name: getattr(expected, f.name) for f in fields(expected)}
    if isinstance(actual, torch.Tensor) != isinstance(expected, torch.Tensor):
        prefix = f"{context}: " if context else ""
        raise AssertionError(
            f"{prefix}type mismatch {type(actual).__name__} != {type(expected).__name__}"
        )
    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        prefix = f"{context}: " if context else ""
        if actual.dtype != expected.dtype:
            raise AssertionError(f"{prefix}dtype mismatch {actual.dtype} != {expected.dtype}")
        if actual.shape != expected.shape:
            raise AssertionError(f"{prefix}shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}")
        actual_bytes = _tensor_bytes(actual)
        expected_bytes = _tensor_bytes(expected)
        if actual_bytes.device != expected_bytes.device:
            actual_bytes = actual_bytes.to("cpu")
            expected_bytes = expected_bytes.to("cpu")
        if not torch.equal(actual_bytes, expected_bytes):
            diff_count = int((actual_bytes != expected_bytes).sum().item())
            raise AssertionError(
                f"{prefix}bitwise tensor mismatch ({diff_count} of {actual_bytes.numel()} bytes differ, "
                f"dtype={actual.dtype}, shape={tuple(actual.shape)})"
            )
        return
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        actual_keys = set(actual.keys())
        expected_keys = set(expected.keys())
        if actual_keys != expected_keys:
            raise AssertionError(
                f"{context}: output keys mismatch {actual_keys!r} != {expected_keys!r}"
            )
        for key in actual:
            sub = f"{context}.{key}" if context else str(key)
            default_compare_outputs(actual[key], expected[key], context=sub)
        return
    if isinstance(actual, (tuple, list)) and isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise AssertionError(f"{context}: sequence length mismatch {len(actual)} != {len(expected)}")
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            sub = f"{context}[{idx}]" if context else f"[{idx}]"
            default_compare_outputs(a_item, e_item, context=sub)
        return
    if not _scalars_bit_equal(actual, expected):
        raise AssertionError(f"{context}: value mismatch {actual!r} != {expected!r}")


def _default_replay_graph(name: str, graph: Any, *, device: Any = None) -> None:
    use_cuda_ctx = _is_cuda_device(device) and torch.cuda.is_available()
    ctx = torch.cuda.device(device) if use_cuda_ctx else nullcontext()
    with ctx:
        if hasattr(graph, "replay") and callable(graph.replay):
            graph.replay()
        elif hasattr(graph, "graph") and hasattr(graph.graph, "replay"):
            graph.graph.replay()
        elif callable(graph):
            graph()
        else:
            raise TypeError(
                f"graph {name!r} is neither replayable nor callable: {type(graph).__name__}"
            )
        if use_cuda_ctx:
            torch.cuda.synchronize(device)


@dataclass(frozen=True)
class GraphZeroingCheckResult:
    """Verification outcome for one captured graph under one or more disposable fill patterns."""

    graph_name: str
    fill_bytes: tuple[int, ...]
    ranges_cleared: int
    total_bytes_cleared: int
    elapsed_ms: float


@dataclass(frozen=True)
class CatalogZeroingReport:
    """Aggregate report across every graph verified in a catalog."""

    results: tuple[GraphZeroingCheckResult, ...]
    normalized_ranges: tuple[tuple[int, int], ...]

    @property
    def total_bytes_cleared_per_replay(self) -> int:
        return sum(size for _, size in self.normalized_ranges)

    @property
    def graph_names(self) -> tuple[str, ...]:
        return tuple(item.graph_name for item in self.results)


def verify_graph_catalog_export_zeroing(
    graphs: Mapping[str, Any],
    export_zero_ranges: Any,
    *,
    read_outputs: Callable[[str], Any],
    fill_bytes: Sequence[int] = (0x00, 0xA5, 0x5A),
    graph_order: Sequence[str] | None = None,
    allow_empty_ranges: bool = False,
    prepare_inputs: Callable[[str], None] | None = None,
    snapshot_state: Callable[[str], Any] | None = None,
    restore_state: Callable[[str, Any], None] | None = None,
    reference_fn: Callable[[str], Any] | None = None,
    replay_fn: Callable[[str, Any], None] | None = None,
    compare_fn: Callable[[str, int, Any, Any], None] | None = None,
    storage: Any = None,
    exclude_dynamic: bool = True,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
    check_zero_allocations: bool = False,
) -> CatalogZeroingReport:
    """Verify every captured graph in `graphs` reproduces exact outputs after clearing/poisoning disposable ranges.

    For each graph in `graph_order` (default: `tuple(graphs)`):
      1. Captures pre-prepare mutable state via `snapshot_state(name)` if supplied, then calls `prepare_inputs(name)` if supplied.
      2. Obtains reference outputs via `reference_fn(name)` if supplied, else via one baseline replay +
         `read_outputs(name)`, deep-cloning tensor outputs so references never alias live buffers.
      3. For each byte in `fill_bytes` (default `(0x00, 0xA5, 0x5A)`, covering export-exact zeroing,
         negative-bit poisoning, and positive-bit poisoning):
         a. Fills every normalized disposable range with `fill_byte`.
         b. Restores initial state via `restore_state(name, state)` if supplied.
         c. Repopulates step inputs via `prepare_inputs(name)` if supplied (so export-zeroed input
            staging buffers such as `prompt_target_tokens` or external tables are freshly written
            after poisoning while untouched scratch and output buffers remain poisoned).
         d. Replays the graph (when `check_zero_allocations=True`, asserts zero CUDA allocator
            allocations/frees during replay; raises `ValueError` if combined with `memset_fn`).
         e. Compares `read_outputs(name)` against the reference outputs.

    Fails closed when `normalized` disposable ranges are empty unless `allow_empty_ranges=True`.
    When `graph_order` is explicitly provided, every key in `graphs` must appear at least once
    so no graph in the catalog is silently skipped.
    """
    normalized = collect_export_zero_ranges(
        export_zero_ranges,
        storage=storage,
        exclude_dynamic=exclude_dynamic,
    )
    return _verify_graph_catalog(
        graphs,
        normalized,
        read_outputs=read_outputs,
        fill_bytes=fill_bytes,
        graph_order=graph_order,
        allow_empty_ranges=allow_empty_ranges,
        prepare_inputs=prepare_inputs,
        snapshot_state=snapshot_state,
        restore_state=restore_state,
        reference_fn=reference_fn,
        replay_fn=replay_fn,
        compare_fn=compare_fn,
        device=device,
        stream=stream,
        memset_fn=memset_fn,
        check_zero_allocations=check_zero_allocations,
    )


def _verify_graph_catalog(
    graphs: Mapping[str, Any],
    normalized: tuple[tuple[int, int], ...],
    *,
    read_outputs: Callable[[str], Any],
    fill_bytes: Sequence[int] = (0x00, 0xA5, 0x5A),
    graph_order: Sequence[str] | None = None,
    allow_empty_ranges: bool = False,
    prepare_inputs: Callable[[str], None] | None = None,
    snapshot_state: Callable[[str], Any] | None = None,
    restore_state: Callable[[str, Any], None] | None = None,
    reference_fn: Callable[[str], Any] | None = None,
    replay_fn: Callable[[str, Any], None] | None = None,
    compare_fn: Callable[[str, int, Any, Any], None] | None = None,
    device: torch.device | int | str | None = None,
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
    check_zero_allocations: bool = False,
) -> CatalogZeroingReport:
    if not graphs:
        raise ValueError("graph catalog must not be empty")
    patterns = tuple(_validate_fill_byte(b) for b in fill_bytes)
    if not patterns:
        raise ValueError("fill_bytes must contain at least one byte pattern")
    if check_zero_allocations and memset_fn is not None:
        raise ValueError(
            "check_zero_allocations=True cannot be combined with a custom memset_fn"
        )
    order = tuple(graphs.keys()) if graph_order is None else tuple(graph_order)
    if not order:
        raise ValueError("graph_order must not be empty")
    missing = [name for name in order if name not in graphs]
    if missing:
        raise KeyError(f"graph_order references unknown graph(s): {missing}")
    omitted = [name for name in graphs if name not in order]
    if omitted:
        raise ValueError(f"graph_order omits catalog graph(s): {omitted}")
    if not normalized and not allow_empty_ranges:
        raise ValueError(
            "no non-empty export-disposable ranges remain after normalization/filtering "
            "(pass allow_empty_ranges=True to allow a no-op check)"
        )
    total_bytes = sum(size for _, size in normalized)
    device = _checked_stream_device(device, stream)
    using_default_replay = replay_fn is None
    replay = replay_fn or (
        lambda name, graph: _default_replay_graph(name, graph, device=device)
    )

    # Phase 1: capture every unpoisoned baseline across the full catalog BEFORE any disposable
    # fill so an earlier graph's poison bytes can never corrupt a later graph's baseline.
    baselines: list[tuple[str, Any, Any, Any, float]] = []
    for name in order:
        t0 = time.monotonic()
        graph = graphs[name]
        _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
        initial_state = snapshot_state(name) if snapshot_state is not None else None
        if snapshot_state is not None:
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            state_tensors = _collect_leaf_tensors(initial_state, prefix="snapshot_state")
            if state_tensors:
                overlaps = check_disposable_ranges_disjoint_from_buffers(
                    normalized,
                    {f"#{idx}:{path}": tensor for idx, (path, tensor) in enumerate(state_tensors)},
                )
                if overlaps:
                    details = "; ".join(
                        f"{o.buffer_name} [0x{o.buffer_start:x}, 0x{o.buffer_end:x}) "
                        f"overlaps disposable [0x{o.zero_start:x}, 0x{o.zero_end:x})"
                        for o in overlaps
                    )
                    raise ValueError(
                        f"snapshot_state({name!r}) returned tensor(s) inside disposable ranges "
                        f"(return CPU clones when running inside CoreStorage): {details}"
                    )
        if prepare_inputs is not None:
            prepare_inputs(name)
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
        if reference_fn is not None:
            ref = reference_fn(name)
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            expected = clone_output_tree(ref, to_cpu=True)
        else:
            replay(name, graph)
            if not (using_default_replay and _is_cuda_device(device)):
                _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            raw_expected = read_outputs(name)
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            expected = clone_output_tree(raw_expected, to_cpu=True)
        _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
        if restore_state is not None:
            restore_state(name, initial_state)
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
        baselines.append((name, graph, initial_state, expected, time.monotonic() - t0))

    # Phase 2: poison and replay every graph against its unpoisoned Phase 1 baseline.
    results: list[GraphZeroingCheckResult] = []
    for name, graph, initial_state, expected, baseline_s in baselines:
        t0 = time.monotonic()
        for byte in patterns:
            # Already drained before each pattern pass (after Phase 1 or previous compare),
            # so skip the redundant pre-fill synchronize inside the catalog loop.
            _fill_normalized_ranges(
                normalized,
                byte_value=byte,
                device=device,
                stream=stream,
                memset_fn=memset_fn,
                sync_before=False,
            )
            if restore_state is not None:
                restore_state(name, initial_state)
                _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            if prepare_inputs is not None:
                prepare_inputs(name)
                _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            before_stats = (
                _read_cuda_alloc_stats(device, stream=stream)
                if check_zero_allocations
                else None
            )
            replay(name, graph)
            if not (using_default_replay and _is_cuda_device(device)):
                _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            if before_stats is not None:
                after_stats = _read_cuda_alloc_stats(device, stream=stream)
                for key in _ALLOC_STAT_KEYS:
                    if before_stats[key] != after_stats[key]:
                        raise AssertionError(
                            f"graph {name!r} (fill=0x{byte:02x}) changed CUDA allocator counter "
                            f"{key}: {before_stats[key]} -> {after_stats[key]}"
                        )
            actual = read_outputs(name)
            _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            if compare_fn is not None:
                compare_fn(name, byte, actual, expected)
                _sync_cuda_if_needed(device, memset_fn=memset_fn, stream=stream)
            else:
                default_compare_outputs(
                    actual,
                    expected,
                    context=f"graph {name!r} after disposable fill 0x{byte:02x}",
                )

        results.append(
            GraphZeroingCheckResult(
                graph_name=name,
                fill_bytes=patterns,
                ranges_cleared=len(normalized),
                total_bytes_cleared=total_bytes,
                elapsed_ms=round((baseline_s + (time.monotonic() - t0)) * 1000.0, 3),
            )
        )

    return CatalogZeroingReport(results=tuple(results), normalized_ranges=normalized)


def verify_prepared_model_export_zeroing(
    prepared: Any,
    *,
    read_outputs: Callable[[str], Any],
    storage: Any = None,
    exclude_dynamic: bool = True,
    fill_bytes: Sequence[int] = (0x00, 0xA5, 0x5A),
    graph_order: Sequence[str] | None = None,
    allow_empty_ranges: bool = False,
    prepare_inputs: Callable[[str], None] | None = None,
    snapshot_state: Callable[[str], Any] | None = None,
    restore_state: Callable[[str, Any], None] | None = None,
    reference_fn: Callable[[str], Any] | None = None,
    replay_fn: Callable[[str, Any], None] | None = None,
    compare_fn: Callable[[str, int, Any, Any], None] | None = None,
    persistent_buffers: Mapping[str, torch.Tensor] | None = None,
    check_buffer_disjoint: bool = False,
    allowed_buffer_overlaps: Iterable[str] = (),
    stream: Any = None,
    memset_fn: Callable[[int, int, int], None] | None = None,
    check_zero_allocations: bool = False,
) -> CatalogZeroingReport:
    """Verify every serving graph in a `PreparedModel`/`PreparedExecution` catalog after disposable clearing.

    Requires `storage=<CoreStorage>` when `exclude_dynamic=True` (default) so dynamic VMM regions
    with unmapped virtual tails are excluded before raw `cuMemsetD8` fills; synthetic callers
    without `CoreStorage` must opt out explicitly via `exclude_dynamic=False`.

    Official `PreparedModel.buffers` intentionally includes export-zeroed I/O buffers (such as
    `completion_records`, prompt logprobs, or external staging tables) alongside persistent
    buffers. Pass `persistent_buffers` to enforce disjointness against persistent buffers directly,
    or opt into checking all `prepared.buffers` via `check_buffer_disjoint=True` with explicit
    `allowed_buffer_overlaps`.
    """
    if exclude_dynamic and storage is None:
        raise ValueError(
            "verify_prepared_model_export_zeroing requires storage=<CoreStorage> when "
            "exclude_dynamic=True so dynamic VMM regions are excluded before raw cuMemsetD8 fills; "
            "pass storage=core_storage or explicitly opt out with exclude_dynamic=False"
        )
    serving_graphs = getattr(prepared, "serving_graphs", None)
    all_graphs = getattr(prepared, "graphs", None)
    if serving_graphs is not None:
        if isinstance(serving_graphs, Mapping):
            graphs = serving_graphs
        else:
            if not isinstance(all_graphs, Mapping):
                raise TypeError(
                    "verify_prepared_model_export_zeroing requires prepared.graphs mapping "
                    "when prepared.serving_graphs is a sequence of graph names"
                )
            names = tuple(serving_graphs)
            missing = [name for name in names if name not in all_graphs]
            if missing:
                raise KeyError(
                    f"prepared.serving_graphs names graphs missing from prepared.graphs: {missing!r}"
                )
            graphs = {name: all_graphs[name] for name in names}
    else:
        signatures = getattr(prepared, "signatures", None)
        if isinstance(all_graphs, Mapping) and signatures is not None:
            names = tuple(signatures)
            missing = [name for name in names if name not in all_graphs]
            if missing:
                raise KeyError(
                    f"prepared.signatures names graphs missing from prepared.graphs: {missing!r}"
                )
            graphs = {name: all_graphs[name] for name in names}
        else:
            raise TypeError(
                "verify_prepared_model_export_zeroing requires prepared.serving_graphs "
                "(or prepared.graphs paired with prepared.signatures)"
            )
    ranges = collect_export_zero_ranges(prepared, storage=storage, exclude_dynamic=exclude_dynamic)
    if persistent_buffers is not None:
        assert_disposable_ranges_disjoint(
            ranges,
            persistent_buffers,
            allowed_buffers=allowed_buffer_overlaps,
        )
    if check_buffer_disjoint:
        if not hasattr(prepared, "buffers"):
            raise TypeError(
                "check_buffer_disjoint=True requires prepared.buffers mapping"
            )
        assert_disposable_ranges_disjoint(
            ranges,
            prepared.buffers,
            allowed_buffers=allowed_buffer_overlaps,
        )
    return _verify_graph_catalog(
        graphs,
        ranges,
        read_outputs=read_outputs,
        fill_bytes=fill_bytes,
        graph_order=graph_order,
        allow_empty_ranges=allow_empty_ranges,
        prepare_inputs=prepare_inputs,
        snapshot_state=snapshot_state,
        restore_state=restore_state,
        reference_fn=reference_fn,
        replay_fn=replay_fn,
        compare_fn=compare_fn,
        device=getattr(prepared, "device", None),
        stream=stream,
        memset_fn=memset_fn,
        check_zero_allocations=check_zero_allocations,
    )
