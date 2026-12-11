# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""JIT compilation and Ignition-AOT torch.library custom-op registration for LoRA swap/compute kernels."""

from __future__ import annotations

from functools import cache
import hashlib
import functools
import os
import stat
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load
from ignition.components import async_transfer

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SOURCES = ("bindings.cpp", "lora_swap.cu", "lora_kernels.cu")
_HEADERS = ("lora_common.cuh",)


_LOADED: dict[tuple[str, int, int, int], Any] = {}


def _csrc_digest() -> str:
    h = hashlib.sha256()
    for name in (*_HEADERS, *_SOURCES):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update((_CSRC_DIR / name).read_bytes())
        h.update(b"\0")
    h.update(b"async_transfer_abi.h\0" + async_transfer.header_path().read_bytes())
    h.update(f"{torch.__version__}|{torch.version.cuda}".encode("utf-8"))
    return h.hexdigest()[:16]


def _validate_trusted_ancestors(path: Path, *, label: str = "native build cache") -> tuple[Path, list[Path]]:
    """Verify every existing ancestor prevents untrusted entry replacement; return (abs_path, missing_tail)."""
    if ".." in path.parts:
        raise PermissionError(f"refusing parent-traversal component in {label} path: {path}")
    abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
    if ".." in abs_path.parts:
        raise PermissionError(f"refusing parent-traversal component in {label} path: {abs_path}")
    uid = os.getuid() if hasattr(os, "getuid") else None
    cur = Path("/")
    missing: list[Path] = []
    for part in abs_path.parts[1:]:
        cur = cur / part
        if missing:
            missing.append(cur)
            continue
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            missing.append(cur)
            continue
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"refusing symlink in {label} path: {cur}")
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"non-directory component in {label} path: {cur}")
        if uid is not None and st.st_uid not in (0, uid):
            raise PermissionError(f"untrusted owner on {label} ancestor: {cur}")
        # Require non-writable by group/other OR sticky bit set (e.g. root-owned /tmp, /var/tmp).
        if (st.st_mode & 0o022) != 0 and (st.st_mode & stat.S_ISVTX) == 0:
            raise PermissionError(
                f"{label} ancestor {cur} is group/world writable without sticky bit"
            )
    return abs_path, missing


def _ensure_private_dir(path: Path) -> None:
    try:
        path.mkdir(mode=0o700, parents=False, exist_ok=False)
    except FileExistsError:
        pass
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"refusing symlink or non-directory native build path: {path}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(f"native build directory {path} is not owned by current user")
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f"native build directory {path} must not be group/world writable")


@cache
def _build(cache_dir: Path, sm_major: int, sm_minor: int, digest: str) -> Any:
    abs_cache, missing = _validate_trusted_ancestors(cache_dir)
    for d in missing:
        _ensure_private_dir(d)
    _, still_missing = _validate_trusted_ancestors(abs_cache)
    if still_missing:
        raise PermissionError(f"native build cache path disappeared during validation: {abs_cache}")
    parent = abs_cache / "flare-lora-swap"
    _ensure_private_dir(parent)
    build = parent / f"sm_{sm_major}{sm_minor}_{digest}"
    _ensure_private_dir(build)
    gencode = f"-gencode=arch=compute_{sm_major}{sm_minor},code=sm_{sm_major}{sm_minor}"
    return load(
        name=f"flare_lora_swap_ext_{sm_major}{sm_minor}_{digest}",
        sources=[str(_CSRC_DIR / s) for s in _SOURCES],
        extra_include_paths=[str(_CSRC_DIR), str(async_transfer.include_dir())],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-lineinfo",
            gencode,
        ],
        build_directory=str(build),
        verbose=False,
    )


@functools.lru_cache(maxsize=64)
def _normalized_cache_key(cache_dir: str) -> str:
    return os.path.abspath(os.path.expanduser(cache_dir))


def initialize(cache_dir: Path | str, device: torch.device | int | None = None) -> Any:
    """Compile (or reuse cached) SM-matched CUDA extension for LoRA swap and projection kernels."""
    abs_key = _normalized_cache_key(str(cache_dir))
    if device is not None and torch.cuda.is_available():
        dev_idx = torch.device(device).index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(dev_idx)
        cached = _LOADED.get((abs_key, dev_idx, major, minor))
        if cached is not None:
            return cached
    abs_cache, _ = _validate_trusted_ancestors(Path(cache_dir).expanduser())
    if not torch.cuda.is_available():
        raise RuntimeError("flare_lora CUDA extension requires CUDA")
    dev = torch.cuda.current_device() if device is None else torch.device(device).index
    if dev is None:
        dev = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev)
    cached = _LOADED.get((abs_key, dev, major, minor))
    if cached is not None:
        return cached
    mod = _build(abs_cache, major, minor, _csrc_digest())
    _LOADED[(abs_key, dev, major, minor)] = mod
    return mod


@torch.library.custom_op(
    "flare_lora::ensure_resident",
    mutates_args=(
        "control",
        "dev_comp",
        "dir_meta",
        "device_pool",
        "vram_slot",
        "vram_owner",
        "vram_last_use",
        "vram_pin_step",
        "ram_slot",
        "ram_owner",
        "ram_last_use",
        "ram_pin_step",
        "comp_expected",
        "out_token_slots",
    ),
)
def ensure_resident_op(
    control: torch.Tensor,
    dev_comp: torch.Tensor,
    dir_meta: torch.Tensor,
    device_pool: torch.Tensor,
    vram_slot: torch.Tensor,
    vram_owner: torch.Tensor,
    vram_last_use: torch.Tensor,
    vram_pin_step: torch.Tensor,
    ram_slot: torch.Tensor,
    ram_owner: torch.Tensor,
    ram_last_use: torch.Tensor,
    ram_pin_step: torch.Tensor,
    comp_expected: torch.Tensor,
    token_adapter_ids: torch.Tensor,
    token_scales: torch.Tensor,
    out_token_slots: torch.Tensor,
    num_adapters: int,
    slab_bytes: int,
    resident_mode: int,
    cache_dir: str,
) -> None:
    mod = initialize(cache_dir, device=device_pool.device)
    mod.lora_ensure_resident(
        control,
        dev_comp,
        dir_meta,
        device_pool,
        vram_slot,
        vram_owner,
        vram_last_use,
        vram_pin_step,
        ram_slot,
        ram_owner,
        ram_last_use,
        ram_pin_step,
        comp_expected,
        token_adapter_ids,
        token_scales,
        out_token_slots,
        int(num_adapters),
        int(slab_bytes),
        int(resident_mode),
    )


@ensure_resident_op.register_fake
def _ensure_resident_fake(
    control: torch.Tensor,
    dev_comp: torch.Tensor,
    dir_meta: torch.Tensor,
    device_pool: torch.Tensor,
    vram_slot: torch.Tensor,
    vram_owner: torch.Tensor,
    vram_last_use: torch.Tensor,
    vram_pin_step: torch.Tensor,
    ram_slot: torch.Tensor,
    ram_owner: torch.Tensor,
    ram_last_use: torch.Tensor,
    ram_pin_step: torch.Tensor,
    comp_expected: torch.Tensor,
    token_adapter_ids: torch.Tensor,
    token_scales: torch.Tensor,
    out_token_slots: torch.Tensor,
    num_adapters: int,
    slab_bytes: int,
    resident_mode: int,
    cache_dir: str,
) -> None:
    return None


@torch.library.custom_op(
    "flare_lora::apply_add",
    mutates_args=("y", "mid_scratch"),
)
def apply_add_op(
    x: torch.Tensor,
    y: torch.Tensor,
    mid_scratch: torch.Tensor,
    device_pool: torch.Tensor,
    dir_meta: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    off_a: int,
    off_b: int,
    slab_bytes: int,
    pad_rank: int,
    in_features: int,
    out_features: int,
    out_col_offset: int,
    cache_dir: str,
) -> None:
    mod = initialize(cache_dir, device=x.device)
    mod.lora_apply_add(
        x,
        y,
        mid_scratch,
        device_pool,
        dir_meta,
        token_slots,
        token_scales,
        int(off_a),
        int(off_b),
        int(slab_bytes),
        int(pad_rank),
        int(in_features),
        int(out_features),
        int(out_col_offset),
    )


@apply_add_op.register_fake
def _apply_add_fake(
    x: torch.Tensor,
    y: torch.Tensor,
    mid_scratch: torch.Tensor,
    device_pool: torch.Tensor,
    dir_meta: torch.Tensor,
    token_slots: torch.Tensor,
    token_scales: torch.Tensor,
    off_a: int,
    off_b: int,
    slab_bytes: int,
    pad_rank: int,
    in_features: int,
    out_features: int,
    out_col_offset: int,
    cache_dir: str,
) -> None:
    return None
