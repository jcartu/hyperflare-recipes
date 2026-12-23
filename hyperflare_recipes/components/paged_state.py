# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continuation rows and heterogeneous page regions with runtime-sized backing."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

from ignition.components.state import StateStorage

KV_CACHE_DTYPES = ("fp8", "nvfp4")
ISOCAST_KV_CACHE_DTYPES = ("fp8", "nvfp4", "isocast")
NVFP4_PAGE_TOKENS = 128
NVFP4_HEAD_DIM = 128
NVFP4_BLOCK_SIZE = 16
ISOCAST_CELL_SIZE = 32
ISOCAST_SUPPORTED_PAGE_TOKENS = (128, 512)
ISOCAST_SUPPORTED_HEAD_DIMS = (64, 128, 256)


def validate_kv_cache_dtype(kv_cache_dtype: str) -> str:
    """Validate a recipe paged KV cache precision selector."""
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(f"unsupported kv_cache_dtype: {kv_cache_dtype!r}; expected one of {KV_CACHE_DTYPES}")
    return kv_cache_dtype


def validate_isocast_kv_cache_dtype(kv_cache_dtype: str) -> str:
    """Validate a paged KV cache precision selector for recipes that support IsoCast."""
    if kv_cache_dtype not in ISOCAST_KV_CACHE_DTYPES:
        raise ValueError(
            f"unsupported kv_cache_dtype: {kv_cache_dtype!r}; expected one of {ISOCAST_KV_CACHE_DTYPES}"
        )
    return kv_cache_dtype


def nvfp4_kv_page_specs(prefix: str, *, page_tokens: int, kv_heads: int, head_dim: int):
    """Yield the four byte-plane page specs of one block-16 ``nvfp4_4o6k`` KV layer."""
    if page_tokens != NVFP4_PAGE_TOKENS:
        raise ValueError(f"nvfp4_4o6k paged KV requires page_tokens={NVFP4_PAGE_TOKENS}, got {page_tokens}")
    if head_dim != NVFP4_HEAD_DIM:
        raise ValueError(f"nvfp4_4o6k paged KV requires head_dim={NVFP4_HEAD_DIM}, got {head_dim}")
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"nvfp4_4o6k paged KV requires positive integer kv_heads, got {kv_heads!r}")
    data_bytes = page_tokens * kv_heads * (head_dim // 2)
    scale_bytes = page_tokens * kv_heads * (head_dim // NVFP4_BLOCK_SIZE)
    yield f"{prefix}.key", (data_bytes,)
    yield f"{prefix}.key_scales", (scale_bytes,)
    yield f"{prefix}.value", (data_bytes,)
    yield f"{prefix}.value_scales", (scale_bytes,)


def isocast_p1_row_stride_bytes(head_dim: int) -> int:
    """Return the 128-byte-aligned IsoCast v3 Pass-1 cell stride in bytes."""
    if head_dim not in ISOCAST_SUPPORTED_HEAD_DIMS:
        raise ValueError(f"IsoCast paged KV requires head_dim in {ISOCAST_SUPPORTED_HEAD_DIMS}, got {head_dim}")
    return 2 * head_dim + 8 * head_dim + 64 + 64


def isocast_kv_page_specs(prefix: str, *, page_tokens: int, kv_heads: int, head_dim: int):
    """Yield the six byte-plane page specs of one IsoCast v3 KV layer (Antonio Fiumano / repne_00603_12051).

    At ``page_tokens=128`` (4 cells per Helios page) and ``head_dim=128``, total bytes per page per KV head
    are 19,232 B (41.31% smaller than FP8 32,768 B, 3.41x smaller than BF16 65,536 B).
    """
    if page_tokens not in ISOCAST_SUPPORTED_PAGE_TOKENS:
        raise ValueError(
            f"IsoCast paged KV requires page_tokens in {ISOCAST_SUPPORTED_PAGE_TOKENS}, got {page_tokens}"
        )
    if head_dim not in ISOCAST_SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"IsoCast paged KV requires head_dim in {ISOCAST_SUPPORTED_HEAD_DIMS}, got {head_dim}"
        )
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"IsoCast paged KV requires positive integer kv_heads, got {kv_heads!r}")
    page_cells = page_tokens // ISOCAST_CELL_SIZE
    p1_stride = isocast_p1_row_stride_bytes(head_dim)
    yield f"{prefix}.isocast_p1", (kv_heads * page_cells * p1_stride,)
    yield f"{prefix}.isocast_cell_stats", (kv_heads * page_cells * 4 * 2,)
    yield f"{prefix}.isocast_mo", (kv_heads * page_cells * head_dim * 2,)
    yield f"{prefix}.isocast_v", (kv_heads * page_cells * (head_dim // 16) * 2 * 32 * 4,)
    yield f"{prefix}.isocast_s_v", (kv_heads * page_cells * 32 * 2,)
    yield f"{prefix}.isocast_k_lsb", (kv_heads * page_cells * 2 * (head_dim // 32) * 32 * 4,)


def isocast_page_bytes_per_layer(*, page_tokens: int, kv_heads: int, head_dim: int) -> int:
    """Return total bytes per physical page across all 6 IsoCast planes for one global layer."""
    return sum(shape[0] for _, shape in isocast_kv_page_specs("_", page_tokens=page_tokens, kv_heads=kv_heads, head_dim=head_dim))


def isocast_continuation_specs(
    prefix: str,
    *,
    kv_heads: int,
    head_dim: int,
    exact_tail_tokens: int,
):
    """Yield per-request continuation-row state specs for one IsoCast global layer."""
    if type(exact_tail_tokens) is not int or exact_tail_tokens <= 0:
        raise ValueError(f"exact_tail_tokens must be positive int, got {exact_tail_tokens!r}")
    yield f"{prefix}.isocast_k_raw", (kv_heads, exact_tail_tokens, head_dim), torch.bfloat16
    yield f"{prefix}.isocast_v_raw", (kv_heads, exact_tail_tokens, head_dim), torch.bfloat16
    yield f"{prefix}.isocast_lam_d", (kv_heads, head_dim), torch.float32
    yield f"{prefix}.isocast_signs_q", (kv_heads, head_dim), torch.float32
    yield f"{prefix}.isocast_signs_k", (kv_heads, head_dim), torch.float32


@dataclass(frozen=True)
class PagedStateStorage(StateStorage):
    pages: dict[str, torch.Tensor]
    reserved_backing: torch.Tensor

    @classmethod
    def allocate(
        cls, layout, page_specs, slots, pages, device, *, storage=None, maximum_pages=None, maximum_rows=None,
        backed_slots=None, pinned_pages: Iterable[str] = (),
    ):
        """Keep the named KV planes on device when Helios extends the cache into host memory."""
        if type(pages) is not int or pages <= 0:
            raise ValueError("cache requires positive logical page capacity")
        maximum = pages if storage is None else maximum_pages
        if type(maximum) is not int or maximum < pages:
            raise ValueError("virtual cache extent must cover prepared physical pages")
        if isinstance(pinned_pages, (str, bytes, Mapping)) or not isinstance(pinned_pages, Iterable):
            raise ValueError("pinned_pages must be an iterable of page names")
        pinned = set()
        for name in pinned_pages:
            if not isinstance(name, str) or not name:
                raise ValueError("pinned_pages must contain nonempty strings")
            if name in pinned:
                raise ValueError(f"duplicate name in pinned_pages: {name!r}")
            pinned.add(name)
        if pinned:
            page_specs = tuple(page_specs)
            unknown = pinned.difference(name for name, _ in page_specs)
            if unknown:
                raise ValueError(f"unknown page names in pinned_pages: {sorted(unknown)}")
        backing = StateStorage.allocate(layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots)
        regions = {}
        for name, shape in page_specs:
            if storage is None:
                regions[name] = torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
            else:
                options = dict(group="KV_PAGES", maximum=maximum, units=pages)
                if name in pinned:
                    options["pin_in_device"] = True
                regions[name] = storage.device_allocate(name, (maximum, *shape), torch.uint8, **options)
        backing.memory_capacity[1] = pages
        reserved = backing.backing
        if storage is not None:
            from ignition.preparation.storage_views import tensor_from_pointer as _tensor_from_pointer

            region = next(r for r in storage.dynamic_regions if r.address == backing.backing.data_ptr())
            reserved = _tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=backing.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions, reserved)

    def reserved_region(self, name):
        """Expose reserved rows to kernels whose admission checks bound physical rows."""
        region = self.layout.region(name)
        return (
            self.reserved_backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(self.reserved_backing.shape[0], *region.shape)
        )

    @property
    def last_hidden(self):
        return self.region("last_hidden")

    def partial_pages(self):
        return self.pages.items()

    def nvfp4_kv_views(
        self, prefix: str, *, page_tokens: int, kv_heads: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(k_cache, k_scales, v_cache, v_scales)`` token-major uint8 views of one layer."""
        if page_tokens != NVFP4_PAGE_TOKENS or head_dim != NVFP4_HEAD_DIM:
            raise ValueError(
                f"nvfp4_4o6k paged KV requires page_tokens={NVFP4_PAGE_TOKENS} and head_dim={NVFP4_HEAD_DIM}"
            )
        data_shape = (-1, page_tokens, kv_heads, head_dim // 2)
        scale_shape = (-1, page_tokens, kv_heads, head_dim // NVFP4_BLOCK_SIZE)
        return (
            self.pages[f"{prefix}.key"].view(*data_shape),
            self.pages[f"{prefix}.key_scales"].view(*scale_shape),
            self.pages[f"{prefix}.value"].view(*data_shape),
            self.pages[f"{prefix}.value_scales"].view(*scale_shape),
        )

    def isocast_kv_views(
        self, prefix: str, *, page_tokens: int, kv_heads: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the 6 typed IsoCast v3 page-plane views for one global layer."""
        if page_tokens not in ISOCAST_SUPPORTED_PAGE_TOKENS:
            raise ValueError(
                f"IsoCast paged KV requires page_tokens in {ISOCAST_SUPPORTED_PAGE_TOKENS}, got {page_tokens}"
            )
        if head_dim not in ISOCAST_SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"IsoCast paged KV requires head_dim in {ISOCAST_SUPPORTED_HEAD_DIMS}, got {head_dim}"
            )
        pc = page_tokens // ISOCAST_CELL_SIZE
        p1_stride = isocast_p1_row_stride_bytes(head_dim)
        return (
            self.pages[f"{prefix}.isocast_p1"].view(-1, kv_heads, pc, p1_stride),
            self.pages[f"{prefix}.isocast_cell_stats"].view(torch.float16).view(-1, kv_heads, pc, 4),
            self.pages[f"{prefix}.isocast_mo"].view(torch.bfloat16).view(-1, kv_heads, pc, head_dim),
            self.pages[f"{prefix}.isocast_v"].view(torch.int32).view(-1, kv_heads, pc, head_dim // 16, 2, 32),
            self.pages[f"{prefix}.isocast_s_v"].view(torch.float16).view(-1, kv_heads, pc, 32),
            self.pages[f"{prefix}.isocast_k_lsb"].view(torch.int32).view(-1, kv_heads, pc, 2, head_dim // 32, 32),
        )

    def isocast_continuation_views(self, prefix: str) -> dict[str, torch.Tensor]:
        """Return reserved continuation-row views for one IsoCast global layer."""
        return {
            "k_raw": self.reserved_region(f"{prefix}.isocast_k_raw"),
            "v_raw": self.reserved_region(f"{prefix}.isocast_v_raw"),
            "lam_d": self.reserved_region(f"{prefix}.isocast_lam_d"),
            "signs_q": self.reserved_region(f"{prefix}.isocast_signs_q"),
            "signs_k": self.reserved_region(f"{prefix}.isocast_signs_k"),
        }

    def clear_for_preparation(self):
        self.backing[:int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
