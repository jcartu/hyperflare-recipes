# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-side causal sliding-window physical slot builder for dual-bank sparse MLA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.preparation.triton import warmup_triton


DEFAULT_SWA_WINDOW: int = 128

# Key order matches ignition.preparation.triton._launch_options so warmup and runtime share one cache key.
_BASE_LAUNCH_OPTIONS: dict[str, int] = {
    "num_warps": 4,
    "num_ctas": 1,
    "num_stages": 3,
}


@triton.jit(
    do_not_specialize=(
        "pt_stride_row",
        "max_requests",
        "max_pages",
        "page_size",
        "window_size",
        "ring_capacity",
        "out_width",
    )
)
def _swa_slot_builder_kernel(
    positions_ptr,
    requests_ptr,
    page_tables_ptr,
    out_indices_ptr,
    out_lengths_ptr,
    pos_stride,
    req_stride,
    pt_stride_row,
    out_stride_row,
    out_len_stride,
    max_requests,
    max_pages,
    page_size,
    window_size,
    ring_capacity,
    out_width,
    BLOCK_W: tl.constexpr,
):
    """Build causal sliding-window physical KV slot indices and lengths, one CTA per token."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_W)
    out_mask = k < out_width
    out_row_ptr = out_indices_ptr + row * out_stride_row
    out_ptrs = out_row_ptr + k.to(tl.int64)
    len_ptr = out_lengths_ptr + row * out_len_stride

    pos = tl.load(positions_ptr + row * pos_stride).to(tl.int64)
    req = tl.load(requests_ptr + row * req_stride).to(tl.int64)
    active = (pos >= 0) & (req >= 0) & (req < max_requests)

    if not active:
        tl.store(out_ptrs, tl.full((BLOCK_W,), -1, dtype=tl.int32), mask=out_mask)
        tl.store(len_ptr, 0)
        return

    start = tl.maximum(pos - window_size + 1, 0)
    count = (pos - start + 1).to(tl.int32)

    valid_k = k < count
    # Even masked lanes must not advance past INT64_MAX.
    safe_k = tl.where(valid_k, k, 0).to(tl.int64)
    p = start + safe_k
    if ring_capacity > 0:
        mapped_p = p % ring_capacity
    else:
        mapped_p = p

    page_idx = mapped_p // page_size
    page_off = mapped_p % page_size
    in_table = valid_k & (page_idx >= 0) & (page_idx < max_pages)
    safe_page_idx = tl.where(in_table, page_idx, 0)
    page_id = tl.load(
        page_tables_ptr + req * pt_stride_row + safe_page_idx,
        mask=in_table,
        other=-1,
    ).to(tl.int64)
    slot_i64 = page_id * page_size + page_off
    slot_valid = in_table & (page_id >= 0) & (slot_i64 <= 2147483647)
    physical_slot = tl.where(slot_valid, slot_i64, -1).to(tl.int32)

    tl.store(out_ptrs, physical_slot, mask=out_mask)
    tl.store(len_ptr, count)


def _block_width(out_width: int) -> int:
    return max(16, int(triton.next_power_of_2(out_width)))


def _normalize_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_initialized():
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _describe_invalid_scalar(value: object) -> str:
    return f"{type(value).__name__} instance" if isinstance(value, torch.Tensor) else repr(value)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 2**31:
        raise ValueError(
            f"SWA slot builder {name} must be a positive int below 2**31, got {_describe_invalid_scalar(value)}"
        )
    return value


def _validate_ring_capacity(ring_capacity: int, window_size: int) -> int:
    if isinstance(ring_capacity, bool) or not isinstance(ring_capacity, int) or not 0 <= ring_capacity < 2**31:
        raise ValueError(
            f"SWA slot builder ring_capacity must be an int in [0, 2**31), got {_describe_invalid_scalar(ring_capacity)}"
        )
    if ring_capacity > 0 and ring_capacity < window_size:
        raise ValueError(
            f"SWA slot builder ring_capacity ({ring_capacity}) must be 0 or >= window_size ({window_size})"
        )
    return ring_capacity


def _validate_swa_outputs(
    indices: torch.Tensor | None,
    lengths: torch.Tensor | None,
    *,
    window_size: int,
    max_window: int | None,
    device: torch.device | None,
    tokens: int | torch.SymInt | None = None,
) -> tuple[int, torch.device | None]:
    if max_window is not None:
        _validate_positive_int("max_window", max_window)
        if max_window < window_size:
            raise ValueError(f"SWA slot builder max_window ({max_window}) must be >= window_size ({window_size})")

    if indices is not None:
        if (
            not isinstance(indices, torch.Tensor)
            or indices.layout != torch.strided
            or indices.ndim != 2
            or indices.dtype != torch.int32
            or indices.shape[0] >= 2**31
            or not window_size <= indices.shape[1] < 2**31
            or indices.stride(1) != 1
            or indices.stride(0) < 0
            or (indices.stride(0) < indices.shape[1] and indices.shape[0] > 1)
        ):
            raise ValueError(
                f"SWA slot builder extra_selected_indices must be int32 [tokens, >= {window_size}] "
                "with dimensions below 2**31, unit inner stride and non-overlapping rows"
            )
        if tokens is not None and indices.shape[0] != tokens:
            raise ValueError(f"SWA slot builder extra_selected_indices must have {tokens} rows")
        if max_window is not None and indices.shape[1] != max_window:
            raise ValueError(
                f"SWA slot builder extra_selected_indices width ({indices.shape[1]}) "
                f"does not match max_window ({max_window})"
            )
        tokens, max_window = indices.shape

    block_w = _block_width(window_size if max_window is None else max_window)
    if block_w > tl.core.TRITON_MAX_TENSOR_NUMEL:
        raise ValueError(
            f"SWA slot builder window_size or max_window requires block width {block_w}, "
            f"exceeding TRITON_MAX_TENSOR_NUMEL ({tl.core.TRITON_MAX_TENSOR_NUMEL})"
        )
    if lengths is not None and (
        not isinstance(lengths, torch.Tensor)
        or lengths.layout != torch.strided
        or lengths.ndim != 1
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or lengths.shape[0] >= 2**31
        or (tokens is not None and lengths.shape[0] != tokens)
    ):
        raise ValueError("SWA slot builder extra_selected_lengths must be contiguous int32 [tokens] with tokens < 2**31")

    for output in (indices, lengths):
        if output is not None:
            if device is None:
                device = output.device
            elif device.type == "cuda" and device.index is None and output.device.type == "cuda":
                device = output.device
            elif device != output.device:
                raise ValueError("SWA slot builder output buffers must match the CUDA device")
    if device is not None and device.type != "cuda":
        raise ValueError(f"SWA slot builder requires a CUDA device, got {device}")
    if (
        indices is not None
        and lengths is not None
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and _spans_overlap(indices, lengths)
    ):
        raise ValueError("SWA slot builder outputs extra_selected_indices and extra_selected_lengths must not overlap")
    return block_w if max_window is None else max_window, device


def _validate_swa_operands(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor | None,
    extra_selected_lengths: torch.Tensor | None,
    *,
    page_size: int,
    window_size: int,
    ring_capacity: int,
    max_window: int | None = None,
) -> tuple[int | torch.SymInt, int]:
    _validate_positive_int("page_size", page_size)
    _validate_positive_int("window_size", window_size)
    _validate_ring_capacity(ring_capacity, window_size)

    if (
        not isinstance(positions, torch.Tensor)
        or positions.layout != torch.strided
        or positions.ndim != 1
        or positions.dtype not in (torch.int64, torch.int32)
        or not positions.is_contiguous()
        or positions.shape[0] >= 2**31
    ):
        raise ValueError("SWA slot builder positions must be contiguous 1D int64 or int32 with tokens < 2**31")
    tokens = positions.shape[0]
    if (
        not isinstance(requests, torch.Tensor)
        or requests.layout != torch.strided
        or requests.shape != (tokens,)
        or requests.dtype not in (torch.int32, torch.int64)
        or not requests.is_contiguous()
    ):
        raise ValueError(f"SWA slot builder requests must be contiguous 1D int32 or int64 [{tokens}]")
    if (
        not isinstance(page_tables, torch.Tensor)
        or page_tables.layout != torch.strided
        or page_tables.ndim != 2
        or not 0 < page_tables.shape[0] < 2**31
        or not 0 < page_tables.shape[1] < 2**31
        or page_tables.dtype != torch.int32
        or page_tables.stride(1) != 1
        or page_tables.stride(0) < 0
    ):
        raise ValueError(
            "SWA slot builder page_tables must be 2D int32 [max_requests, max_pages] "
            "with positive dimensions below 2**31, non-negative row stride and unit inner stride"
        )
    if not positions.device == requests.device == page_tables.device:
        raise ValueError("SWA slot builder operands must reside on the same CUDA device")
    width, _ = _validate_swa_outputs(
        extra_selected_indices,
        extra_selected_lengths,
        window_size=window_size,
        max_window=max_window,
        device=positions.device,
        tokens=tokens,
    )
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        for name, output in (
            ("extra_selected_indices", extra_selected_indices),
            ("extra_selected_lengths", extra_selected_lengths),
        ):
            if output is not None and any(_spans_overlap(output, src) for src in (positions, requests, page_tables)):
                raise ValueError(f"SWA slot builder output {name} must not overlap input tensors")
    return tokens, width


def _byte_span(tensor: torch.Tensor) -> tuple[int | None, int, int]:
    itemsize = tensor.element_size()
    if tensor.is_meta or isinstance(tensor, FakeTensor):
        storage = tensor.untyped_storage()._cdata
        start = tensor.storage_offset() * itemsize
    else:
        # Distinct real storage wrappers can point into the same allocation.
        storage = None
        start = tensor.data_ptr()
    extent = 0 if tensor.numel() == 0 else 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return storage, start, start + extent * itemsize


def _spans_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    a_storage, a0, a1 = _byte_span(left)
    b_storage, b0, b1 = _byte_span(right)
    return a_storage == b_storage and a0 < b1 and b0 < a1


def _launch_swa_slot_builder(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    tokens = int(positions.shape[0])
    if tokens == 0:
        return
    out_width = int(extra_selected_indices.shape[1])
    block_w = _block_width(out_width)
    with torch.cuda.device(positions.device):
        _swa_slot_builder_kernel[(tokens,)](
            positions,
            requests,
            page_tables,
            extra_selected_indices,
            extra_selected_lengths,
            positions.stride(0),
            requests.stride(0),
            page_tables.stride(0),
            extra_selected_indices.stride(0),
            extra_selected_lengths.stride(0),
            int(page_tables.shape[0]),
            int(page_tables.shape[1]),
            page_size,
            window_size,
            ring_capacity,
            out_width,
            BLOCK_W=block_w,
            **_BASE_LAUNCH_OPTIONS,
        )


@torch.library.custom_op(
    "flare::build_swa_slots",
    mutates_args=("extra_selected_indices", "extra_selected_lengths"),
)
def _build_swa_slots_op(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    _launch_swa_slot_builder(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size,
        window_size,
        ring_capacity,
    )


@_build_swa_slots_op.register_fake
def _build_swa_slots_fake(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    extra_selected_indices: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    page_size: int,
    window_size: int,
    ring_capacity: int,
) -> None:
    pass


def build_swa_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    *,
    page_size: int,
    window_size: int = DEFAULT_SWA_WINDOW,
    ring_capacity: int = 0,
    max_window: int | None = None,
    extra_selected_indices: torch.Tensor | None = None,
    extra_selected_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build causal sliding-window physical KV slot indices and lengths on device.

    In paged mode (``ring_capacity == 0``), each logical position ``p`` in
    ``[max(0, pos - window_size + 1), pos]`` maps to
    ``page_tables[req, p // page_size] * page_size + (p % page_size)``.
    In ring mode (``ring_capacity > 0``), ``p`` is reduced modulo ``ring_capacity``
    before the page-table lookup. Unused trailing entries and all entries for
    inactive rows (``pos < 0`` or ``req`` outside ``[0, max_requests)``) are
    written as ``-1`` with length ``0``. Within ``[0, length)``, out-of-table
    pages, negative page IDs, and physical slots exceeding ``int32`` max
    (``2**31 - 1``) are written as ``-1`` while ``extra_selected_lengths`` still
    reports the logical window length.
    """
    tokens, width = _validate_swa_operands(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size=page_size,
        window_size=window_size,
        ring_capacity=ring_capacity,
        max_window=max_window,
    )
    if extra_selected_indices is None:
        extra_selected_indices = positions.new_empty((tokens, width), dtype=torch.int32)
    if extra_selected_lengths is None:
        extra_selected_lengths = positions.new_empty((tokens,), dtype=torch.int32)

    _build_swa_slots_op(
        positions,
        requests,
        page_tables,
        extra_selected_indices,
        extra_selected_lengths,
        page_size,
        window_size,
        ring_capacity,
    )
    return extra_selected_indices, extra_selected_lengths


class PreparedSwaSlotBuilder:
    """Prepared causal SWA physical slot builder with pre-warmed Triton specialization.

    Supports both paged (``ring_capacity == 0``) and ring-mapped (``ring_capacity > 0``)
    addressing, caller-owned buffers for static CUDA graph capture, and invocation-local
    allocations for ``torch.compile`` whole-forward compilation.
    """

    def __init__(
        self,
        *,
        page_size: int,
        window_size: int = DEFAULT_SWA_WINDOW,
        max_window: int | None = None,
        ring_capacity: int = 0,
        device: torch.device | str | None = None,
        positions_dtype: torch.dtype = torch.int64,
        requests_dtype: torch.dtype = torch.int32,
        extra_selected_indices: torch.Tensor | None = None,
        extra_selected_lengths: torch.Tensor | None = None,
        warmup: bool = True,
    ) -> None:
        self.page_size = _validate_positive_int("page_size", page_size)
        self.window_size = _validate_positive_int("window_size", window_size)
        self.ring_capacity = _validate_ring_capacity(ring_capacity, self.window_size)

        if positions_dtype not in (torch.int64, torch.int32):
            raise ValueError(f"PreparedSwaSlotBuilder positions_dtype must be int64 or int32, got {positions_dtype}")
        if requests_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"PreparedSwaSlotBuilder requests_dtype must be int32 or int64, got {requests_dtype}")
        self.positions_dtype = positions_dtype
        self.requests_dtype = requests_dtype

        self.max_window, self.device = _validate_swa_outputs(
            extra_selected_indices,
            extra_selected_lengths,
            window_size=self.window_size,
            max_window=max_window,
            device=_normalize_device(device),
        )
        is_fake = detect_fake_mode((extra_selected_indices, extra_selected_lengths)) is not None
        if self.device is not None and self.device.type == "cuda" and self.device.index is None:
            if is_fake:
                self.device = torch.device("cuda", 0)
            elif warmup:
                self.device = torch.device("cuda", torch.cuda.current_device())
        self.extra_selected_indices = extra_selected_indices
        self.extra_selected_lengths = extra_selected_lengths

        if warmup and self.device is not None and not is_fake:
            self._warmup()

    def _warmup(self) -> None:
        assert self.device is not None
        if detect_fake_mode((self.extra_selected_indices, self.extra_selected_lengths)) is not None:
            return
        block_w = _block_width(self.max_window)
        positions = torch.empty((1,), dtype=self.positions_dtype, device=self.device)
        requests = torch.empty((1,), dtype=self.requests_dtype, device=self.device)
        page_tables = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        indices = torch.empty((1, self.max_window), dtype=torch.int32, device=self.device)
        lengths = torch.empty((1,), dtype=torch.int32, device=self.device)
        with torch.cuda.device(self.device):
            warmup_triton(
                _swa_slot_builder_kernel,
                (
                    positions,
                    requests,
                    page_tables,
                    indices,
                    lengths,
                    positions.stride(0),
                    requests.stride(0),
                    page_tables.stride(0),
                    indices.stride(0),
                    lengths.stride(0),
                    1,
                    1,
                    self.page_size,
                    self.window_size,
                    self.ring_capacity,
                    self.max_window,
                ),
                (1,),
                BLOCK_W=block_w,
                **_BASE_LAUNCH_OPTIONS,
            )

    def functional(self) -> PreparedSwaSlotBuilder:
        """Release caller-owned output buffers so calls allocate invocation-local tensors."""
        self.extra_selected_indices = None
        self.extra_selected_lengths = None
        return self

    def __call__(
        self,
        positions: torch.Tensor,
        requests: torch.Tensor,
        page_tables: torch.Tensor,
        *,
        extra_selected_indices: torch.Tensor | None = None,
        extra_selected_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate and return ``(extra_selected_indices, extra_selected_lengths)``."""
        if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
            raise ValueError("PreparedSwaSlotBuilder positions must be a 1D tensor")
        if positions.dtype != self.positions_dtype:
            raise ValueError(f"PreparedSwaSlotBuilder positions must have dtype {self.positions_dtype}")
        if not isinstance(requests, torch.Tensor) or requests.dtype != self.requests_dtype:
            raise ValueError(f"PreparedSwaSlotBuilder requests must have dtype {self.requests_dtype}")
        if self.device is not None and (
            positions.device.type != "cuda" if self.device.index is None else positions.device != self.device
        ):
            raise ValueError(f"PreparedSwaSlotBuilder positions must be on device {self.device}")
        if extra_selected_indices is None:
            extra_selected_indices = self.extra_selected_indices
        if extra_selected_lengths is None:
            extra_selected_lengths = self.extra_selected_lengths

        return build_swa_slots(
            positions,
            requests,
            page_tables,
            page_size=self.page_size,
            window_size=self.window_size,
            ring_capacity=self.ring_capacity,
            max_window=self.max_window,
            extra_selected_indices=extra_selected_indices,
            extra_selected_lengths=extra_selected_lengths,
        )


__all__ = [
    "DEFAULT_SWA_WINDOW",
    "PreparedSwaSlotBuilder",
    "build_swa_slots",
]
