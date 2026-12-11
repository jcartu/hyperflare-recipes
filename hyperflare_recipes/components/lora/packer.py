# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pack heterogeneous-rank LoRA adapters into 4 KiB-aligned Helios AsyncTransfer extents."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import uuid

import torch
from ignition.components import async_transfer

from .kernel_ext import _ensure_private_dir, _validate_trusted_ancestors
from .loader import LoadedLoRAAdapter, LoadedLoRABank, LoRASiteSpec

ALIGN_256 = 256
ALIGN_4K = async_transfer.MIN_ALIGNMENT
EXTENT_RECORD_FMT = "<IIQQ"  # segment_id: u32, flags: u32, offset: u64, nbytes: u64
EXTENT_RECORD_BYTES = struct.calcsize(EXTENT_RECORD_FMT)
assert EXTENT_RECORD_BYTES == async_transfer.EXTENT_ENTRY_BYTES


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o444)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


@dataclass(frozen=True)
class LoRASiteOffsets:
    """Byte offsets of A[pad_rank, in] and B_t[pad_rank, out] inside one adapter slab."""

    site: LoRASiteSpec
    off_a: int
    bytes_a: int
    off_b: int
    bytes_b: int


@dataclass(frozen=True)
class LoRASlabLayout:
    """Uniform byte layout shared by every adapter slab in a LoRA bank."""

    pad_rank: int
    slab_bytes: int
    sites: dict[tuple[int, str], LoRASiteOffsets]
    ordered_sites: tuple[LoRASiteOffsets, ...]

    @classmethod
    def build(cls, sites: tuple[LoRASiteSpec, ...], *, pad_rank: int) -> LoRASlabLayout:
        if pad_rank < 1 or pad_rank % 16 != 0:
            raise ValueError(f"pad_rank must be a positive multiple of 16, got {pad_rank}")
        cursor = 0
        ordered: list[LoRASiteOffsets] = []
        mapping: dict[tuple[int, str], LoRASiteOffsets] = {}
        for site in sites:
            cursor = _align_up(cursor, ALIGN_256)
            off_a = cursor
            bytes_a = pad_rank * site.in_features * 2  # BF16
            cursor = _align_up(off_a + bytes_a, ALIGN_256)
            off_b = cursor
            bytes_b = pad_rank * site.out_features * 2  # BF16
            cursor = off_b + bytes_b
            entry = LoRASiteOffsets(
                site=site,
                off_a=off_a,
                bytes_a=bytes_a,
                off_b=off_b,
                bytes_b=bytes_b,
            )
            key = (site.layer, site.module)
            if key in mapping:
                raise ValueError(f"duplicate LoRA site in slab layout: {key}")
            mapping[key] = entry
            ordered.append(entry)
        slab_bytes = max(ALIGN_4K, _align_up(cursor, ALIGN_4K))
        return cls(
            pad_rank=pad_rank,
            slab_bytes=slab_bytes,
            sites=mapping,
            ordered_sites=tuple(ordered),
        )

    def site_manifest(self) -> list[dict[str, int | str]]:
        return [
            {
                "layer": e.site.layer,
                "module": e.site.module,
                "in": e.site.in_features,
                "out": e.site.out_features,
                "parallelism": e.site.parallelism,
                "off_a": e.off_a,
                "off_b": e.off_b,
            }
            for e in self.ordered_sites
        ]


def pack_adapter_slab(adapter: LoadedLoRAAdapter, layout: LoRASlabLayout) -> torch.Tensor:
    """Pack one adapter into a contiguous uint8 CPU buffer with 4 KiB-aligned slab length.

    Per-site A and B_t tensors are placed at 256-byte-aligned offsets inside the slab, and
    the total slab byte length is rounded up to a 4 KiB multiple for direct-I/O extent packing.
    """
    slab = torch.zeros(layout.slab_bytes, dtype=torch.uint8)
    for entry in layout.ordered_sites:
        key = (entry.site.layer, entry.site.module)
        pair = adapter.weights.get(key)
        if pair is None:
            continue
        a_t, b_t = pair
        a_bytes = a_t.contiguous().view(torch.uint8).reshape(-1)
        b_bytes = b_t.contiguous().view(torch.uint8).reshape(-1)
        if a_bytes.numel() != entry.bytes_a or b_bytes.numel() != entry.bytes_b:
            raise ValueError(
                f"packed byte mismatch for site {key}: "
                f"A={a_bytes.numel()}/{entry.bytes_a}, B={b_bytes.numel()}/{entry.bytes_b}"
            )
        slab[entry.off_a : entry.off_a + entry.bytes_a].copy_(a_bytes)
        slab[entry.off_b : entry.off_b + entry.bytes_b].copy_(b_bytes)
    return slab


def write_lora_extents(
    bank: LoadedLoRABank,
    layout: LoRASlabLayout,
    output_dir: Path | str,
    *,
    rank: int = 0,
    world_size: int = 1,
    allow_cache: bool = True,
) -> tuple[Path, tuple[Path, ...], tuple[str, ...]]:
    """Write Helios AsyncTransfer ABI v1 extent directory and segment file for a LoRA bank.

    Extent IDs are 0-based: extent_id = adapter_index (0 .. num_adapters - 1), corresponding to
    user-facing 1-based CoreParameter `lora_adapter = adapter_index + 1`.
    Cached extents are authenticated against digests derived directly from the loaded source bank
    and layout. During core export, Ignition ingests these staged files into the signed immutable
    core archive, and Helios authenticates the served extent blobs against the publisher signature
    at load time.
    """
    base = Path(output_dir).expanduser()
    abs_base, missing = _validate_trusted_ancestors(base, label="LoRA extent staging")
    for d in missing:
        _ensure_private_dir(d)
    _, still_missing = _validate_trusted_ancestors(abs_base, label="LoRA extent staging")
    if still_missing:
        raise PermissionError(f"LoRA extent root disappeared during validation: {abs_base}")
    _ensure_private_dir(abs_base)
    out = abs_base / f"lora-{bank.bank_sha256[:16]}-tp{world_size}-r{rank}"
    _ensure_private_dir(out)
    seg_name = f"lora_seg_000_r{rank}.bin"
    seg_path = out / seg_name
    dir_path = out / "directory.bin"
    manifest_path = out / "manifest.json"

    expected_seg_bytes = bank.num_adapters * layout.slab_bytes
    expected_dir_bytes = bank.num_adapters * EXTENT_RECORD_BYTES
    expected_sites = layout.site_manifest()

    records = bytearray()
    offset = 0
    for _ in bank.adapters:
        records.extend(struct.pack(EXTENT_RECORD_FMT, 0, 0, offset, layout.slab_bytes))
        offset += layout.slab_bytes
    dir_bytes = bytes(records)
    dir_sha256 = hashlib.sha256(dir_bytes).hexdigest()

    if (
        allow_cache
        and manifest_path.is_file()
        and not manifest_path.is_symlink()
        and seg_path.is_file()
        and not seg_path.is_symlink()
        and dir_path.is_file()
        and not dir_path.is_symlink()
    ):
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                meta.get("bank_sha256") == bank.bank_sha256
                and meta.get("slab_bytes") == layout.slab_bytes
                and meta.get("num_adapters") == bank.num_adapters
                and meta.get("pad_rank") == layout.pad_rank
                and meta.get("sites") == expected_sites
                and seg_path.stat().st_size == expected_seg_bytes
                and dir_path.stat().st_size == expected_dir_bytes
                and _sha256_file(dir_path) == dir_sha256
            ):
                seg_file_sha256 = _sha256_file(seg_path)
                if meta.get("seg_sha256") == seg_file_sha256:
                    # Standalone allow_cache=True re-packs one slab at a time to authenticate
                    # cached segment bytes directly against the loaded source bank (avoiding
                    # redundant disk writes while keeping host RAM bounded by one slab; note
                    # core_storage exports always pass allow_cache=False in runtime.py).
                    expected_seg_hasher = hashlib.sha256()
                    for adapter in bank.adapters:
                        slab = pack_adapter_slab(adapter, layout)
                        expected_seg_hasher.update(memoryview(slab.numpy()))
                    if seg_file_sha256 == expected_seg_hasher.hexdigest():
                        return dir_path, (seg_path,), (seg_name,)
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass

    # Cache miss: stream one packed slab at a time, hashing and writing to temp segment.
    seg_hasher = hashlib.sha256()
    seg_tmp = out / f".{seg_name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with seg_tmp.open("wb") as seg_f:
            for adapter in bank.adapters:
                slab = pack_adapter_slab(adapter, layout)
                mv = memoryview(slab.numpy())
                seg_hasher.update(mv)
                seg_f.write(mv)
            seg_f.flush()
            os.fsync(seg_f.fileno())
        os.chmod(seg_tmp, 0o444)
        os.replace(seg_tmp, seg_path)
        seg_sha256 = seg_hasher.hexdigest()
    except BaseException:
        if seg_tmp.exists():
            try:
                seg_tmp.unlink()
            except OSError:
                pass
        raise

    _atomic_write_bytes(dir_path, dir_bytes)

    manifest = {
        "abi_version": async_transfer.ABI_VERSION,
        "bank_sha256": bank.bank_sha256,
        "world_size": world_size,
        "rank": rank,
        "num_adapters": bank.num_adapters,
        "pad_rank": layout.pad_rank,
        "slab_bytes": layout.slab_bytes,
        "segment": seg_name,
        "seg_sha256": seg_sha256,
        "dir_sha256": dir_sha256,
        "adapters": [
            {
                "id": adapter.adapter_id,
                "name": adapter.name,
                "rank": adapter.rank,
                "alpha": adapter.lora_alpha,
                "scaling": adapter.scaling,
                "sha256": adapter.sha256,
            }
            for adapter in bank.adapters
        ],
        "sites": expected_sites,
    }
    _atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    return dir_path, (seg_path,), (seg_name,)
