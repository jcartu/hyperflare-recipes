# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime pool ownership, Helios AsyncTransfer wiring, startup TuningGraph, and step hooks."""

from __future__ import annotations

import atexit
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import shutil
import struct
import tempfile
import threading
from typing import Any

import torch
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor

from collections.abc import Sequence
from .contract import MAX_LORA_BLEND_SLOTS, resolve_token_lora, resolve_token_lora_blend
from .kernel_ext import (
    _validate_trusted_ancestors,
    apply_add_op,
    ensure_resident_op,
    initialize as init_lora_kernel,
)
from .loader import LoadedLoRABank
from .packer import ALIGN_4K, LoRASlabLayout, pack_adapter_slab, write_lora_extents

DIR_META_LEN = 16
DEFAULT_RING_CAPACITY = 64
DEFAULT_COMPLETION_SLOTS = 64


def _is_metadata_trace(value: torch.Tensor) -> bool:
    # A real-tensor proxy executes the CUDA operations and still needs eager stream ordering.
    return torch.compiler.is_compiling() or (
        get_proxy_mode() is not None and (active_fake_mode() is not None or is_fake(value))
    )


def _current_capture_id(device: torch.device) -> int | None:
    """Return the unique CUDA graph capture ID on `device`'s current stream, or None when not capturing."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    cur = torch.cuda.current_stream(device)
    try:
        from cuda.bindings import driver as cu
    except ImportError as exc:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "cannot determine CUDA graph capture ID while stream capture is active"
                ) from exc
        return None
    res = cu.cuStreamGetCaptureInfo(int(cur.cuda_stream))
    if res[0] != cu.CUresult.CUDA_SUCCESS or len(res) < 3:
        raise RuntimeError(f"cuStreamGetCaptureInfo failed with status {res[0]}")
    if res[1] == cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
        return None
    if res[1] == cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        return int(res[2])
    raise RuntimeError(f"CUDA stream is in invalid capture state: {res[1]}")


class _StepEpoch:
    """Identity token: a compiled step installs a fresh token without reading its predecessor."""

    __slots__ = ()


@dataclass(frozen=True)
class LoRAStepContext:
    """Per-step token-level LoRA routing passed through decoder layers."""

    runtime: LoRARuntime
    token_slots: torch.Tensor   # int32[T] (-1 = base/skip, 0..M-1 = VRAM slot)
    token_scales: torch.Tensor  # float32[T]
    token_offset: int = 0          # disjoint row offset into runtime.mid_scratch
    step_epoch: _StepEpoch | None = None
    capture_id: int | None = None  # CUDA graph capture ID (None for eager contexts)
    blend_slots: torch.Tensor | None = None   # optional int32[K, T] when K > 1 (each lane [T] is contiguous)
    blend_scales: torch.Tensor | None = None  # optional float32[K, T] when K > 1 (each lane [T] is contiguous)

    @property
    def num_blend_slots(self) -> int:
        return 1 if self.blend_slots is None else int(self.blend_slots.shape[0])

    def slice(self, start: int, end: int) -> LoRAStepContext:
        return LoRAStepContext(
            runtime=self.runtime,
            token_slots=self.token_slots[start:end],
            token_scales=self.token_scales[start:end],
            token_offset=self.token_offset + int(start),
            step_epoch=self.step_epoch,
            capture_id=self.capture_id,
            blend_slots=None if self.blend_slots is None else self.blend_slots[:, start:end],
            blend_scales=None if self.blend_scales is None else self.blend_scales[:, start:end],
        )

    def index_select(self, indices: torch.Tensor) -> LoRAStepContext:
        if _is_metadata_trace(indices):
            if self.runtime is not None:
                if self.runtime._closed:
                    raise RuntimeError("LoRARuntime is closed")
                if self.runtime._export_sealed:
                    raise RuntimeError("LoRARuntime is sealed for exported graph execution")
                if self.step_epoch is not self.runtime._active_step_epoch:
                    raise RuntimeError(
                        "stale LoRAStepContext: a newer prepare_step() has invalidated this step's slot bindings"
                    )
            return LoRAStepContext(
                runtime=self.runtime,
                token_slots=torch.index_select(self.token_slots, 0, indices),
                token_scales=torch.index_select(self.token_scales, 0, indices),
                token_offset=self.token_offset,
                step_epoch=self.step_epoch,
                capture_id=self.capture_id,
                blend_slots=None if self.blend_slots is None else torch.index_select(self.blend_slots, 1, indices),
                blend_scales=None if self.blend_scales is None else torch.index_select(self.blend_scales, 1, indices),
            )
        lock = getattr(self.runtime, "_state_lock", None) if self.runtime is not None else None
        with lock if lock is not None else nullcontext():
            if self.runtime is not None:
                if getattr(self.runtime, "_closed", False):
                    raise RuntimeError("LoRARuntime is closed")
                if getattr(self.runtime, "_export_sealed", False):
                    raise RuntimeError("LoRARuntime is sealed for exported graph execution")
                if self.step_epoch is not self.runtime._active_step_epoch:
                    raise RuntimeError(
                        "stale LoRAStepContext: a newer prepare_step() has invalidated this step's slot bindings"
                    )
            is_cuda = self.token_slots.is_cuda
            cur_capture_id = (
                _current_capture_id(self.runtime.device)
                if (is_cuda and self.runtime is not None)
                else None
            )
            capturing = cur_capture_id is not None
            if self.runtime is not None:
                if getattr(self.runtime, "_graph_captured", False) and not capturing:
                    raise RuntimeError(
                        "LoRARuntime cannot execute eager steps once CUDA graph capture has begun"
                    )
                if self.capture_id != cur_capture_id:
                    raise RuntimeError(
                        "LoRAStepContext capture mismatch: captured and eager contexts cannot be mixed across captures"
                    )
            cur_stream = None
            if is_cuda and self.runtime is not None:
                cur_stream = torch.cuda.current_stream(self.runtime.device)
                if self.runtime._step_stream is not None and cur_stream != self.runtime._step_stream:
                    raise RuntimeError(
                        "LoRAStepContext.index_select() must execute on the same CUDA stream as prepare_step()"
                    )
            out = LoRAStepContext(
                runtime=self.runtime,
                token_slots=torch.index_select(self.token_slots, 0, indices),
                token_scales=torch.index_select(self.token_scales, 0, indices),
                token_offset=self.token_offset,
                step_epoch=self.step_epoch,
                capture_id=self.capture_id,
                blend_slots=None if self.blend_slots is None else torch.index_select(self.blend_slots, 1, indices),
                blend_scales=None if self.blend_scales is None else torch.index_select(self.blend_scales, 1, indices),
            )
            if is_cuda and not capturing and self.runtime is not None and cur_stream is not None:
                self.runtime._step_event.record(cur_stream)
                self.runtime._has_step_event = True
            return out


class LoRARuntime:
    """Owns resident or tiered AsyncTransfer LoRA pools, directory state, and projection hooks."""

    blend_slots: int = 1
    allow_negative_scale: bool = False

    def __init__(
        self,
        bank: LoadedLoRABank,
        *,
        device: torch.device,
        device_slots: int,
        max_tokens: int,
        kernel_cache: Path | str,
        max_batch_adapters: int | None = None,
        core_storage: Any = None,
        extents_dir: Path | str | None = None,
        rank: int = 0,
        world_size: int = 1,
        channel_name: str = "lora",
        ring_capacity: int = DEFAULT_RING_CAPACITY,
        completion_slots: int = DEFAULT_COMPLETION_SLOTS,
        blend_slots: int = 1,
        allow_negative_scale: bool = False,
    ) -> None:
        if bank.num_adapters < 1:
            raise ValueError("LoRARuntime requires at least one LoRA adapter")
        if max_tokens < 1:
            raise ValueError("LoRARuntime requires positive max_tokens")
        if type(blend_slots) is not int or not (1 <= blend_slots <= MAX_LORA_BLEND_SLOTS):
            raise ValueError(f"blend_slots must be in 1..{MAX_LORA_BLEND_SLOTS}, got {blend_slots!r}")

        self.blend_slots = blend_slots
        self.allow_negative_scale = bool(allow_negative_scale)
        self._bank_sha256 = bank.bank_sha256
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"LoRARuntime requires a CUDA device, got {dev}")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.layout = LoRASlabLayout.build(bank.sites, pad_rank=bank.pad_rank)
        self.num_adapters = bank.num_adapters
        self.slab_bytes = self.layout.slab_bytes
        self.pad_rank = self.layout.pad_rank
        self.max_tokens = int(max_tokens)
        self.cache_dir = str(Path(kernel_cache).expanduser())
        self.channel_name = channel_name
        self.ring_capacity = int(ring_capacity)
        self.completion_slots = int(completion_slots)
        self.control_bytes = 256 + self.ring_capacity * 64 + self.completion_slots * 8

        effective_slots = (
            self.num_adapters
            if device_slots <= 0 or device_slots >= self.num_adapters
            else int(device_slots)
        )
        if max_batch_adapters is not None:
            if type(max_batch_adapters) is not int or max_batch_adapters < 1:
                raise ValueError(f"max_batch_adapters must be a positive integer, got {max_batch_adapters!r}")
            min_required = min(max_batch_adapters, self.num_adapters)
            if effective_slots < min_required:
                raise ValueError(
                    f"LoRARuntime device_slots ({effective_slots}) must be >= "
                    f"min(max_batch_adapters={max_batch_adapters}, num_adapters={self.num_adapters}) "
                    f"(= {min_required}) so a step never overflows VRAM slots"
                )
        self.device_slots = effective_slots
        self.tiered = effective_slots < self.num_adapters

        self.mod = init_lora_kernel(self.cache_dir, device=self.device)

        self.dir_path: Path | None = None
        self.seg_paths: tuple[Path, ...] = ()
        self.seg_names: tuple[str, ...] = ()
        self._owns_control_region = False
        self.control_region: Any = None
        self._init_graph: Any = None
        self._ephemeral_extents_dir: Path | None = None
        self._active_step_epoch = _StepEpoch()
        self._step_event: torch.cuda.Event = torch.cuda.Event()
        self._has_step_event: bool = False
        self._step_stream: torch.cuda.Stream | None = None
        self._graph_captured: bool = False
        self._closed: bool = False
        self._export_sealed: bool = False
        self._state_lock: threading.RLock = threading.RLock()

        try:
            self._initialize_storage(
                bank=bank,
                core_storage=core_storage,
                extents_dir=extents_dir,
                rank=rank,
                world_size=world_size,
            )
        except BaseException:
            self.close()
            raise

    def _initialize_storage(
        self,
        *,
        bank: LoadedLoRABank,
        core_storage: Any,
        extents_dir: Path | str | None,
        rank: int,
        world_size: int,
    ) -> None:
        if self.tiered:
            if extents_dir is not None:
                if core_storage is not None:
                    raise ValueError(
                        "signed core export must use exporter-private ephemeral extent staging; omit extents_dir"
                    )
                ext_root = Path(extents_dir)
            else:
                # Stage extents in a fresh exporter-private 0700 directory (never a shared cache)
                # under a validated trusted temporary parent until Ignition ingests and signs them.
                tmp_root = Path(tempfile.gettempdir()).expanduser()
                abs_tmp_root, missing_tmp = _validate_trusted_ancestors(
                    tmp_root, label="LoRA temporary extent staging"
                )
                if missing_tmp:
                    raise PermissionError(
                        f"LoRA temporary staging directory does not exist: {tmp_root}"
                    )
                self._ephemeral_extents_dir = Path(
                    tempfile.mkdtemp(prefix="flare-lora-extents-", dir=str(abs_tmp_root))
                )
                ext_root = self._ephemeral_extents_dir
            self.dir_path, self.seg_paths, self.seg_names = write_lora_extents(
                bank,
                self.layout,
                ext_root,
                rank=rank,
                world_size=world_size,
            )
            if core_storage is not None:
                import inspect

                alloc_kwargs: dict[str, Any] = {
                    "shape": (self.device_slots, self.slab_bytes),
                    "dtype": torch.uint8,
                    "group": "DEVICE_POOL",
                    "maximum": self.device_slots,
                    "units": self.device_slots,
                }
                if "minimum" in inspect.signature(core_storage.device_allocate).parameters:
                    alloc_kwargs["minimum"] = self.device_slots
                self.device_pool = core_storage.device_allocate(
                    "lora_device_pool",
                    **alloc_kwargs,
                )
                self.device_pool.zero_()
                self.control_region = core_storage.host_allocate(
                    "lora_control",
                    shape=(self.control_bytes,),
                    dtype=torch.uint8,
                )
                self.control_region.host_view.zero_()
                self.control_tensor = self.control_region.device_view
                self._owns_control_region = False
            else:
                from b12x.sequence import MappedHostAllocation

                self.device_pool = persistent_zeros(
                    (self.device_slots, self.slab_bytes), dtype=torch.uint8, device=self.device
                )
                self.control_region = MappedHostAllocation(
                    (self.control_bytes,), torch.uint8, self.device
                )
                self.control_region.host_view.zero_()
                self.control_tensor = self.control_region.device_view
                self._owns_control_region = True
        else:
            # Resident mode: allocate final persistent pool first and stream each packed CPU slab
            # directly into its destination row without full-bank CPU or duplicate GPU copies.
            self.device_pool = persistent_zeros(
                (self.num_adapters, self.slab_bytes), dtype=torch.uint8, device=self.device
            )
            for idx, adapter in enumerate(bank.adapters):
                self.device_pool[idx].copy_(pack_adapter_slab(adapter, self.layout))
            record_numeric_tensor(self.device_pool)
            self.control_tensor = persistent_zeros((256,), dtype=torch.uint8, device=self.device)

        self.device_completions = persistent_zeros(
            (self.completion_slots,), dtype=torch.int64, device=self.device
        )
        self.comp_expected = persistent_zeros(
            (self.completion_slots,), dtype=torch.int64, device=self.device
        )
        self.dir_meta = persistent_zeros((DIR_META_LEN,), dtype=torch.int64, device=self.device)
        # Keep META_POOL_BASE == 0 before live TuningGraph init: resident mode always uses the
        # Ignition-relocated device_pool tensor pointer, and tiered mode binds the live VA in lora_init.
        self.dir_meta[0] = 0
        self.dir_meta[1] = int(self.device_slots)
        self.dir_meta[2] = 0
        self.dir_meta[3] = int(self.num_adapters)
        self.dir_meta[4] = int(self.slab_bytes)
        self.dir_meta[5] = 0
        self.dir_meta[15] = 0
        self.init_status = persistent_zeros((1,), torch.int32, self.device)

        self.vram_slot = persistent_copy(
            torch.full((self.num_adapters,), -1, dtype=torch.int32, device=self.device)
        )
        self.vram_owner = persistent_copy(
            torch.full((self.device_slots,), -1, dtype=torch.int32, device=self.device)
        )
        self.vram_last_use = persistent_zeros(
            (self.device_slots,), dtype=torch.int64, device=self.device
        )
        self.vram_pin_step = persistent_zeros(
            (self.device_slots,), dtype=torch.int64, device=self.device
        )
        self.ram_slot = persistent_copy(
            torch.full((self.num_adapters,), -1, dtype=torch.int32, device=self.device)
        )
        self.ram_owner = persistent_copy(
            torch.full((self.num_adapters,), -1, dtype=torch.int32, device=self.device)
        )
        self.ram_last_use = persistent_zeros(
            (self.num_adapters,), dtype=torch.int64, device=self.device
        )
        self.ram_pin_step = persistent_zeros(
            (self.num_adapters,), dtype=torch.int64, device=self.device
        )

        # Shared per-step scratch buffers (excluded from exported snapshot via zero_ranges()).
        self.mid_scratch = persistent_zeros(
            (self.max_tokens, self.pad_rank), dtype=torch.float32, device=self.device
        )

        for tensor in (
            self.device_completions,
            self.comp_expected,
            self.dir_meta,
            self.init_status,
            self.vram_slot,
            self.vram_owner,
            self.vram_last_use,
            self.vram_pin_step,
            self.ram_slot,
            self.ram_owner,
            self.ram_last_use,
            self.ram_pin_step,
            self.mid_scratch,
        ):
            record_numeric_tensor(tensor)
        self._step_event.record(torch.cuda.current_stream(self.device))
        self._has_step_event = True

    @property
    def bank_sha256(self) -> str:
        return self._bank_sha256

    def has_site(self, layer: int, module: str) -> bool:
        return (layer, module) in self.layout.sites

    def has_any_site(self, layer: int, modules: tuple[str, ...]) -> bool:
        return any((layer, m) in self.layout.sites for m in modules)

    def has_any_draft_site(self) -> bool:
        return any(module.startswith("draft.") for _, module in self.layout.sites)

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        if not self.tiered:
            return
        buffers["lora_device_pool"] = self.device_pool
        buffers["lora_control"] = self.control_tensor
        buffers["lora_device_completions"] = self.device_completions
        buffers["lora_dir_meta"] = self.dir_meta
        buffers["lora_init_status"] = self.init_status

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        tensors: list[torch.Tensor] = [
            self.mid_scratch,
        ]
        if self.tiered:
            tensors.extend(
                (
                    self.comp_expected,
                    self.vram_slot,
                    self.vram_owner,
                    self.vram_last_use,
                    self.vram_pin_step,
                    self.ram_slot,
                    self.ram_owner,
                    self.ram_last_use,
                    self.ram_pin_step,
                )
            )
        return tuple((int(t.data_ptr()), int(t.numel() * t.element_size())) for t in tensors)

    def async_transfer_channel(self) -> AsyncTransferChannel:
        if not self.tiered:
            raise RuntimeError("resident LoRARuntime does not register an AsyncTransferChannel")
        assert self.dir_path is not None
        # Helios rounds host pools down to 2 MiB; leave room for the final complete slab.
        host_page = 2 << 20
        bank_bytes = self.num_adapters * self.slab_bytes
        max_ram = ((bank_bytes + host_page - 1) // host_page) * host_page
        extra: dict[str, Any] = {}
        if self.seg_names:
            extra["extent_segment_names"] = self.seg_names
        return AsyncTransferChannel(
            name=self.channel_name,
            device_pool="lora_device_pool",
            control_buffer="lora_control",
            control_offset=0,
            control_bytes=self.control_bytes,
            device_completions_buffer="lora_device_completions",
            device_completions_offset=0,
            completion_slots=self.completion_slots,
            ring_capacity=self.ring_capacity,
            max_host_pool_bytes=max_ram,
            alignment=ALIGN_4K,
            extent_directory=str(self.dir_path),
            extent_segments=tuple(str(p) for p in self.seg_paths),
            **extra,
        )

    def build_startup_tuning_graph(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: tuple[str, ...],
    ) -> tuple[dict[str, TuningGraph], dict[str, tuple[TunedBinding, ...]]]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime startup tuning graph has already been sealed")
            if not self.tiered:
                return {}, {}
            if self._graph_captured:
                torch.cuda.synchronize(self.device)
            elif self._has_step_event:
                self._step_event.synchronize()
            # Invalidate any outstanding step contexts before eager lora_init resets slot state.
            self._active_step_epoch = _StepEpoch()
            self._step_stream = None

            def _launch():
                self.mod.lora_init(
                    self.control_tensor,
                    self.device_completions,
                    self.dir_meta,
                    self.device_pool,
                    self.vram_slot,
                    self.vram_owner,
                    self.vram_last_use,
                    self.vram_pin_step,
                    self.ram_slot,
                    self.ram_owner,
                    self.ram_last_use,
                    self.ram_pin_step,
                    self.comp_expected,
                    self.init_status,
                    self.num_adapters,
                    self.slab_bytes,
                    self.device_slots,
                    self.num_adapters,
                )

            with torch.cuda.stream(stream):
                _launch()
            stream.synchronize()

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                _launch()
            stream.synchronize()
            if core_storage is not None:
                record_export_graph(graph, core_storage)
            if self._init_graph is not None:
                self._init_graph.reset()
            self._init_graph = graph
            self._graph_captured = True
            self._export_sealed = True
            tuner = TuningGraph(
                graph=graph,
                outputs=("lora_dir_meta",),
                status_buffer="lora_init_status",
            )
            binding = TunedBinding(buffer="lora_dir_meta", tuning_graph="lora_init")
            bindings = {name: (binding,) for name in serving_graph_names}
            return {"lora_init": tuner}, bindings

    def export_kwargs(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: tuple[str, ...],
    ) -> dict[str, Any]:
        if not self.tiered:
            return {}
        tuning_graphs, tuned_bindings = self.build_startup_tuning_graph(
            stream=stream,
            graph_pool=graph_pool,
            core_storage=core_storage,
            serving_graph_names=serving_graph_names,
        )
        return {
            "async_transfers": (self.async_transfer_channel(),),
            "tuning_graphs": tuning_graphs,
            "tuned_bindings": tuned_bindings,
        }

    def prepare_step(
        self,
        lora_adapters: torch.Tensor,
        lora_scales: torch.Tensor,
        request_ids: torch.Tensor,
        live_mask: torch.Tensor,
    ) -> LoRAStepContext:
        """Resolve per-token adapters and ensure all active adapters are resident in VRAM.

        Outside CUDA graph capture, enforces cross-stream GPU ordering via ``self._step_event`` so
        previously queued projections on any stream complete before slot residency or ``mid_scratch``
        can be reused. Captured graphs execute sequentially on the engine's execution stream (or must
        be externally synchronized across streams between graph launches).
        """
        if _is_metadata_trace(lora_adapters):
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            token_adapters, token_scales = resolve_token_lora(
                lora_adapters,
                lora_scales,
                request_ids,
                live_mask,
                num_adapters=self.num_adapters,
                allow_negative_scale=self.allow_negative_scale,
            )
            num_tokens = int(token_adapters.numel())
            if num_tokens > self.max_tokens:
                raise ValueError(
                    f"LoRA step token count {num_tokens} exceeds configured max_tokens {self.max_tokens}"
                )
            token_slots = torch.empty_like(token_adapters, dtype=torch.int32)
            ensure_resident_op(
                self.control_tensor,
                self.device_completions,
                self.dir_meta,
                self.device_pool,
                self.vram_slot,
                self.vram_owner,
                self.vram_last_use,
                self.vram_pin_step,
                self.ram_slot,
                self.ram_owner,
                self.ram_last_use,
                self.ram_pin_step,
                self.comp_expected,
                token_adapters,
                token_scales,
                token_slots,
                self.num_adapters,
                self.slab_bytes,
                0 if self.tiered else 1,
                self.cache_dir,
            )
            self._active_step_epoch = _StepEpoch()
            return LoRAStepContext(
                runtime=self,
                token_slots=token_slots,
                token_scales=token_scales,
                step_epoch=self._active_step_epoch,
            )
        with self._state_lock:
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            cur_capture_id = _current_capture_id(self.device)
            capturing = cur_capture_id is not None
            if self._graph_captured and not capturing:
                raise RuntimeError(
                    "LoRARuntime cannot execute eager steps once CUDA graph capture has begun"
                )
            cur_stream = torch.cuda.current_stream(self.device)
            if not capturing and self._has_step_event:
                cur_stream.wait_event(self._step_event)
            token_adapters, token_scales = resolve_token_lora(
                lora_adapters,
                lora_scales,
                request_ids,
                live_mask,
                num_adapters=self.num_adapters,
                allow_negative_scale=self.allow_negative_scale,
            )
            num_tokens = int(token_adapters.numel())
            if num_tokens > self.max_tokens:
                raise ValueError(
                    f"LoRA step token count {num_tokens} exceeds configured max_tokens {self.max_tokens}"
                )
            token_slots = torch.empty_like(token_adapters, dtype=torch.int32)
            ensure_resident_op(
                self.control_tensor,
                self.device_completions,
                self.dir_meta,
                self.device_pool,
                self.vram_slot,
                self.vram_owner,
                self.vram_last_use,
                self.vram_pin_step,
                self.ram_slot,
                self.ram_owner,
                self.ram_last_use,
                self.ram_pin_step,
                self.comp_expected,
                token_adapters,
                token_scales,
                token_slots,
                self.num_adapters,
                self.slab_bytes,
                0 if self.tiered else 1,
                self.cache_dir,
            )
            self._step_stream = cur_stream
            if capturing:
                self._graph_captured = True
            else:
                self._step_event.record(cur_stream)
                self._has_step_event = True
            self._active_step_epoch = _StepEpoch()
            return LoRAStepContext(
                runtime=self,
                token_slots=token_slots,
                token_scales=token_scales,
                step_epoch=self._active_step_epoch,
                capture_id=cur_capture_id,
            )

    def prepare_step_blend(
        self,
        lora_adapters_seq: Sequence[torch.Tensor],
        lora_scales_seq: Sequence[torch.Tensor],
        request_ids: torch.Tensor,
        live_mask: torch.Tensor,
    ) -> LoRAStepContext:
        """Resolve K per-request blended LoRA lanes and atomically pin all active adapters in VRAM."""
        k_blend = len(lora_adapters_seq)
        if k_blend == 1:
            return self.prepare_step(lora_adapters_seq[0], lora_scales_seq[0], request_ids, live_mask)
        if k_blend != self.blend_slots:
            raise ValueError(
                f"prepare_step_blend received {k_blend} blend slots, expected configured blend_slots={self.blend_slots}"
            )
        if _is_metadata_trace(lora_adapters_seq[0]):
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            adapters_2d, scales_2d = resolve_token_lora_blend(
                lora_adapters_seq,
                lora_scales_seq,
                request_ids,
                live_mask,
                num_adapters=self.num_adapters,
                allow_negative_scale=self.allow_negative_scale,
            )
            num_tokens = int(adapters_2d.shape[1])
            if num_tokens > self.max_tokens:
                raise ValueError(
                    f"LoRA step token count {num_tokens} exceeds configured max_tokens {self.max_tokens}"
                )
            flat_adapters = adapters_2d.view(-1)
            flat_scales = scales_2d.view(-1)
            flat_slots = torch.empty_like(flat_adapters, dtype=torch.int32)
            ensure_resident_op(
                self.control_tensor,
                self.device_completions,
                self.dir_meta,
                self.device_pool,
                self.vram_slot,
                self.vram_owner,
                self.vram_last_use,
                self.vram_pin_step,
                self.ram_slot,
                self.ram_owner,
                self.ram_last_use,
                self.ram_pin_step,
                self.comp_expected,
                flat_adapters,
                flat_scales,
                flat_slots,
                self.num_adapters,
                self.slab_bytes,
                0 if self.tiered else 1,
                self.cache_dir,
            )
            slots_2d = flat_slots.view(k_blend, num_tokens)
            self._active_step_epoch = _StepEpoch()
            return LoRAStepContext(
                runtime=self,
                token_slots=slots_2d[0],
                token_scales=scales_2d[0],
                step_epoch=self._active_step_epoch,
                blend_slots=slots_2d,
                blend_scales=scales_2d,
            )
        with self._state_lock:
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            cur_capture_id = _current_capture_id(self.device)
            capturing = cur_capture_id is not None
            if self._graph_captured and not capturing:
                raise RuntimeError(
                    "LoRARuntime cannot execute eager steps once CUDA graph capture has begun"
                )
            cur_stream = torch.cuda.current_stream(self.device)
            if not capturing and self._has_step_event:
                cur_stream.wait_event(self._step_event)
            adapters_2d, scales_2d = resolve_token_lora_blend(
                lora_adapters_seq,
                lora_scales_seq,
                request_ids,
                live_mask,
                num_adapters=self.num_adapters,
                allow_negative_scale=self.allow_negative_scale,
            )
            num_tokens = int(adapters_2d.shape[1])
            if num_tokens > self.max_tokens:
                raise ValueError(
                    f"LoRA step token count {num_tokens} exceeds configured max_tokens {self.max_tokens}"
                )
            flat_adapters = adapters_2d.view(-1)
            flat_scales = scales_2d.view(-1)
            flat_slots = torch.empty_like(flat_adapters, dtype=torch.int32)
            ensure_resident_op(
                self.control_tensor,
                self.device_completions,
                self.dir_meta,
                self.device_pool,
                self.vram_slot,
                self.vram_owner,
                self.vram_last_use,
                self.vram_pin_step,
                self.ram_slot,
                self.ram_owner,
                self.ram_last_use,
                self.ram_pin_step,
                self.comp_expected,
                flat_adapters,
                flat_scales,
                flat_slots,
                self.num_adapters,
                self.slab_bytes,
                0 if self.tiered else 1,
                self.cache_dir,
            )
            slots_2d = flat_slots.view(k_blend, num_tokens)
            self._step_stream = cur_stream
            if capturing:
                self._graph_captured = True
            else:
                self._step_event.record(cur_stream)
                self._has_step_event = True
            self._active_step_epoch = _StepEpoch()
            return LoRAStepContext(
                runtime=self,
                token_slots=slots_2d[0],
                token_scales=scales_2d[0],
                step_epoch=self._active_step_epoch,
                capture_id=cur_capture_id,
                blend_slots=slots_2d,
                blend_scales=scales_2d,
            )

    def _apply_lanes(
        self,
        step_ctx: LoRAStepContext,
        x: torch.Tensor,
        y: torch.Tensor,
        mid_slice: torch.Tensor,
        entry: Any,
        out_col_offset: int,
    ) -> None:
        if step_ctx.blend_slots is None:
            apply_add_op(
                x,
                y,
                mid_slice,
                self.device_pool,
                self.dir_meta,
                step_ctx.token_slots,
                step_ctx.token_scales,
                entry.off_a,
                entry.off_b,
                self.slab_bytes,
                self.pad_rank,
                entry.site.in_features,
                entry.site.out_features,
                int(out_col_offset),
                self.cache_dir,
            )
            return
        k_blend = int(step_ctx.blend_slots.shape[0])
        assert step_ctx.blend_scales is not None
        for lane in range(k_blend):
            apply_add_op(
                x,
                y,
                mid_slice,
                self.device_pool,
                self.dir_meta,
                step_ctx.blend_slots[lane],
                step_ctx.blend_scales[lane],
                entry.off_a,
                entry.off_b,
                self.slab_bytes,
                self.pad_rank,
                entry.site.in_features,
                entry.site.out_features,
                int(out_col_offset),
                self.cache_dir,
            )

    def apply_projection(
        self,
        step_ctx: LoRAStepContext | None,
        layer: int,
        module: str,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        out_col_offset: int = 0,
    ) -> torch.Tensor:
        """Add heterogeneous per-token LoRA delta to y[:, out_col_offset : out_col_offset + out] in-place."""
        if _is_metadata_trace(x):
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            if step_ctx is None:
                return y
            if step_ctx.runtime is not self or step_ctx.step_epoch is not self._active_step_epoch:
                raise RuntimeError(
                    "stale LoRAStepContext: a newer prepare_step() has invalidated this step's slot bindings"
                )
            entry = self.layout.sites.get((layer, module))
            if entry is None:
                return y
            if step_ctx.token_offset < 0 or step_ctx.token_offset + x.shape[0] > self.mid_scratch.shape[0]:
                raise ValueError(
                    f"LoRA step_ctx.token_offset={step_ctx.token_offset} + tokens={x.shape[0]} "
                    f"exceeds mid_scratch capacity {self.mid_scratch.shape[0]}"
                )
            mid_slice = self.mid_scratch[step_ctx.token_offset : step_ctx.token_offset + x.shape[0]]
            self._apply_lanes(step_ctx, x, y, mid_slice, entry, int(out_col_offset))
            return y
        with self._state_lock:
            if self._closed:
                raise RuntimeError("LoRARuntime is closed")
            if self._export_sealed:
                raise RuntimeError("LoRARuntime is sealed for exported graph execution")
            if step_ctx is None:
                return y
            if step_ctx.runtime is not self or step_ctx.step_epoch is not self._active_step_epoch:
                raise RuntimeError(
                    "stale LoRAStepContext: a newer prepare_step() has invalidated this step's slot bindings"
                )
            is_cuda = x.is_cuda
            cur_capture_id = _current_capture_id(self.device) if is_cuda else None
            capturing = cur_capture_id is not None
            if self._graph_captured and not capturing:
                raise RuntimeError(
                    "LoRARuntime cannot execute eager steps once CUDA graph capture has begun"
                )
            if step_ctx.capture_id != cur_capture_id:
                raise RuntimeError(
                    "LoRAStepContext capture mismatch: captured and eager contexts cannot be mixed across captures"
                )
            entry = self.layout.sites.get((layer, module))
            if entry is None:
                return y
            cur_stream = None
            if is_cuda:
                cur_stream = torch.cuda.current_stream(self.device)
                if self._step_stream is not None and cur_stream != self._step_stream:
                    raise RuntimeError(
                        "LoRARuntime.apply_projection() must execute on the same CUDA stream as prepare_step()"
                    )
            mid_slice = self.mid_scratch[step_ctx.token_offset : step_ctx.token_offset + x.shape[0]]
            self._apply_lanes(step_ctx, x, y, mid_slice, entry, int(out_col_offset))
            if is_cuda and not capturing and cur_stream is not None:
                self._step_event.record(cur_stream)
                self._has_step_event = True
            return y

    def close(self) -> None:
        """Drain queued GPU work, verify standalone worker quiescence, and release runtime resources.

        For standalone tiered runtimes (`core_storage=None`) that own `control_region`, callers
        must stop and quiesce the host AsyncTransfer worker (and finish any externally launched
        CUDA graph replays) before calling `close()`. If the worker is still running or has
        unretired transfers, `close()` refuses to unmap `control_region` and raises `RuntimeError`.
        """
        with self._state_lock:
            if self._closed:
                return
            worker_busy = False
            try:
                # 1. Drain GPU work while any host worker can still make forward progress.
                if self._graph_captured:
                    try:
                        torch.cuda.synchronize(self.device)
                    except Exception:
                        pass
                elif self._has_step_event:
                    try:
                        self._step_event.synchronize()
                    except Exception:
                        pass

                if self._init_graph is not None:
                    graph = self._init_graph
                    self._init_graph = None
                    try:
                        graph.reset()
                    except Exception:
                        pass

                # 2. Verify standalone worker quiescence before unmapping owned control memory.
                if self._owns_control_region and self.control_region is not None:
                    ctrl_view = getattr(self.control_region, "host_view", None)
                    if ctrl_view is not None:
                        ctrl_bytes = bytes(ctrl_view.numpy()[:256])
                        if len(ctrl_bytes) >= 256:
                            cmd_tail = struct.unpack_from("<Q", ctrl_bytes, 64)[0]
                            cmd_head = struct.unpack_from("<Q", ctrl_bytes, 128)[0]
                            worker_state = struct.unpack_from("<I", ctrl_bytes, 136)[0]
                            submitted_cmds = struct.unpack_from("<Q", ctrl_bytes, 192)[0]
                            retired_cmds = (
                                struct.unpack_from("<Q", ctrl_bytes, 200)[0]
                                + struct.unpack_from("<Q", ctrl_bytes, 208)[0]
                                + struct.unpack_from("<Q", ctrl_bytes, 216)[0]
                            )
                            active_inflight = struct.unpack_from("<Q", ctrl_bytes, 248)[0]
                            if (
                                worker_state == 1
                                or cmd_tail != cmd_head
                                or active_inflight != 0
                                or submitted_cmds != retired_cmds
                            ):
                                worker_busy = True
                                raise RuntimeError(
                                    "cannot close LoRARuntime while AsyncTransfer worker is still "
                                    "running or has in-flight transfers; stop and quiesce the worker first"
                                )
                    region = self.control_region
                    self.control_region = None
                    self.control_tensor = None
                    try:
                        region.close()
                    except Exception:
                        pass
            finally:
                if not worker_busy:
                    self._closed = True
                    self._active_step_epoch = _StepEpoch()
                    self._step_stream = None
                    if self._ephemeral_extents_dir is not None:
                        ephemeral = self._ephemeral_extents_dir
                        self._ephemeral_extents_dir = None
                        if self._export_sealed:
                            # Ignition releases preparation resources (calling close()) BEFORE
                            # Assemble core payloads reads the staged extent files; defer removal
                            # until normal interpreter exit so payload ingestion succeeds (best-effort cleanup).
                            atexit.register(shutil.rmtree, str(ephemeral), True)
                        else:
                            shutil.rmtree(ephemeral, ignore_errors=True)
