# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime pool ownership, Helios AsyncTransfer wiring, startup TuningGraph, and step hooks."""

from __future__ import annotations

from collections.abc import Mapping

import atexit
from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any

import torch
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.components import async_transfer
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_recipes.lora_parameters import validate_device_slots
from .contract import resolve_token_lora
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

try:
    from cuda.bindings import driver as _CU_DRIVER
except ImportError:
    _CU_DRIVER = None


class _ControlHeader(ctypes.Structure):
    """Named view of flare::async_transfer::ControlHeader from async_transfer_abi.h."""

    _fields_ = [
        # Cache line 0 (bytes 0..64): immutable startup geometry.
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ring_capacity", ctypes.c_uint32),
        ("completion_slots", ctypes.c_uint32),
        ("extent_count", ctypes.c_uint32),
        ("alignment", ctypes.c_uint32),
        ("device_pool_base", ctypes.c_uint64),
        ("device_pool_bytes", ctypes.c_uint64),
        ("host_pool_bytes", ctypes.c_uint64),
        ("device_completions_base", ctypes.c_uint64),
        ("_pad0", ctypes.c_uint64),
        # Cache line 1 (bytes 64..128): GPU producer doorbells.
        ("cmd_tail", ctypes.c_uint64),
        ("active_epoch", ctypes.c_uint64),
        ("_pad1", ctypes.c_uint64 * 6),
        # Cache line 2 (bytes 128..192): host consumer progress and lifecycle state.
        ("cmd_head", ctypes.c_uint64),
        ("worker_state", ctypes.c_uint32),
        ("last_error", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint64 * 6),
        # Cache line 3 (bytes 192..256): lock-free host telemetry counters.
        ("submitted_cmds", ctypes.c_uint64),
        ("completed_cmds", ctypes.c_uint64),
        ("canceled_cmds", ctypes.c_uint64),
        ("rejected_cmds", ctypes.c_uint64),
        ("bytes_disk_to_host", ctypes.c_uint64),
        ("bytes_host_to_dev", ctypes.c_uint64),
        ("bytes_disk_to_dev", ctypes.c_uint64),
        ("active_inflight", ctypes.c_uint64),
    ]


if ctypes.sizeof(_ControlHeader) != async_transfer.HEADER_BYTES:
    raise RuntimeError(
        f"_ControlHeader size {ctypes.sizeof(_ControlHeader)} != async_transfer.HEADER_BYTES "
        f"({async_transfer.HEADER_BYTES})"
    )


def _read_control_header(ctrl_bytes: bytes) -> _ControlHeader:
    return _ControlHeader.from_buffer_copy(ctrl_bytes[: async_transfer.HEADER_BYTES])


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
    cu = _CU_DRIVER
    if cu is None:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "cannot determine CUDA graph capture ID while stream capture is active"
                )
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

    def slice(self, start: int, end: int) -> LoRAStepContext:
        return LoRAStepContext(
            runtime=self.runtime,
            token_slots=self.token_slots[start:end],
            token_scales=self.token_scales[start:end],
            token_offset=self.token_offset + int(start),
            step_epoch=self.step_epoch,
            capture_id=self.capture_id,
        )

    def index_select(self, indices: torch.Tensor) -> LoRAStepContext:
        if self.token_offset != 0:
            raise ValueError(
                f"LoRAStepContext.index_select() requires token_offset == 0, got {self.token_offset}"
            )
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
            )
            if is_cuda and not capturing and self.runtime is not None and cur_stream is not None:
                self.runtime._step_event.record(cur_stream)
                self.runtime._has_step_event = True
            return out


class LoRARuntime:
    """Owns resident or tiered AsyncTransfer LoRA pools, directory state, and projection hooks."""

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
    ) -> None:
        if bank.num_adapters < 1:
            raise ValueError("LoRARuntime requires at least one LoRA adapter")
        if max_tokens < 1:
            raise ValueError("LoRARuntime requires positive max_tokens")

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
        if type(ring_capacity) is not int or ring_capacity < 16 or (ring_capacity & (ring_capacity - 1)) != 0:
            raise ValueError(f"ring_capacity must be a power of two >= 16, got {ring_capacity!r}")
        if type(completion_slots) is not int or completion_slots < 4:
            raise ValueError(f"completion_slots must be an integer >= 4, got {completion_slots!r}")
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.control_bytes = async_transfer.HEADER_BYTES + self.ring_capacity * async_transfer.COMMAND_BYTES + self.completion_slots * 8

        effective_batch_adapters = (
            min(self.max_tokens, self.num_adapters)
            if max_batch_adapters is None
            else max_batch_adapters
        )
        effective_slots = validate_device_slots(
            device_slots,
            self.num_adapters,
            effective_batch_adapters,
            error_cls=ValueError,
            label="LoRARuntime device_slots",
            concurrency_label="max_batch_adapters",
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
                allow_cache=extents_dir is not None,
            )
            if core_storage is not None:
                self.device_pool = core_storage.device_allocate(
                    "lora_device_pool", shape=(self.device_slots, self.slab_bytes), dtype=torch.uint8,
                    group="DEVICE_POOL", minimum=self.device_slots, maximum=self.device_slots, units=self.device_slots,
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
                from ignition.preparation.storage_views import MappedHostAllocation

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
            self.control_tensor = persistent_zeros((async_transfer.HEADER_BYTES,), dtype=torch.uint8, device=self.device)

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

        # Per-adapter FP32 alpha/r (or rsLoRA alpha/sqrt(r)) scaling table (index 0 = base 0.0).
        self.adapter_scalings = persistent_copy(
            torch.tensor(
                [0.0, *(float(a.scaling) for a in bank.adapters)],
                dtype=torch.float32,
                device=self.device,
            )
        )

        # Shared per-step scratch buffers (excluded from exported snapshot via zero_ranges()).
        self.mid_scratch = persistent_zeros(
            (self.max_tokens, self.pad_rank), dtype=torch.float32, device=self.device
        )

        for tensor in (
            self.adapter_scalings,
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

    def __getstate__(self) -> dict[str, Any]:
        # Worker tracing needs tensor layouts, not host mappings, CUDA/C++ handles, locks, or cleanup rights.
        return vars(self) | {
            "mod": None,
            "control_region": None,
            "_owns_control_region": False,
            "_init_graph": None,
            "_ephemeral_extents_dir": None,
            "_step_event": None,
            "_has_step_event": False,
            "_step_stream": None,
            "_state_lock": None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._state_lock is None:
            self._state_lock = threading.RLock()

    @property
    def bank_sha256(self) -> str:
        return self._bank_sha256

    def has_site(self, layer: int, module: str) -> bool:
        return (layer, module) in self.layout.sites

    def has_any_site(self, layer: int, modules: tuple[str, ...]) -> bool:
        return any((layer, m) in self.layout.sites for m in modules)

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
                    self.init_status,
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
            # Clear the warmup failure code written against the zeroed export-time control header;
            # live startup replays lora_init against the engine's initialized ControlHeader.
            self.init_status.zero_()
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

    @staticmethod
    def merge_export_kwargs(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
        """Merge LoRA export async_transfers, tuning_graphs, and tuned_bindings into an export kwargs dict."""
        if not extra:
            return dict(base)
        merged_async = (*base.get("async_transfers", ()), *extra.get("async_transfers", ()))
        merged_tuners = {**base.get("tuning_graphs", {}), **extra.get("tuning_graphs", {})}
        base_bindings = base.get("tuned_bindings", {})
        extra_bindings = extra.get("tuned_bindings", {})
        merged_bindings = {
            gname: (*base_bindings.get(gname, ()), *extra_bindings.get(gname, ()))
            for gname in dict.fromkeys((*base_bindings, *extra_bindings))
        }
        return {
            **base,
            "async_transfers": merged_async,
            "tuning_graphs": merged_tuners,
            "tuned_bindings": merged_bindings,
        }

    def _apply_adapter_scalings(
        self,
        token_adapters: torch.Tensor,
        token_scales: torch.Tensor,
    ) -> torch.Tensor:
        adapter_scalings = getattr(self, "adapter_scalings", None)
        if adapter_scalings is None:
            return token_scales
        clamped = token_adapters.clamp(0, self.num_adapters).to(torch.int64)
        return token_scales * torch.index_select(adapter_scalings, 0, clamped)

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
            effective_scales = self._apply_adapter_scalings(token_adapters, token_scales)
            self._active_step_epoch = _StepEpoch()
            return LoRAStepContext(
                runtime=self,
                token_slots=token_slots,
                token_scales=effective_scales,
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
            effective_scales = self._apply_adapter_scalings(token_adapters, token_scales)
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
                token_scales=effective_scales,
                step_epoch=self._active_step_epoch,
                capture_id=cur_capture_id,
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
            if step_ctx.token_offset < 0 or step_ctx.token_offset + x.shape[0] > self.mid_scratch.shape[0]:
                raise ValueError(
                    f"LoRA step_ctx.token_offset={step_ctx.token_offset} + tokens={x.shape[0]} "
                    f"exceeds mid_scratch capacity {self.mid_scratch.shape[0]}"
                )
            cur_stream = None
            if is_cuda:
                cur_stream = torch.cuda.current_stream(self.device)
                if self._step_stream is not None and cur_stream != self._step_stream:
                    raise RuntimeError(
                        "LoRARuntime.apply_projection() must execute on the same CUDA stream as prepare_step()"
                    )
            mid_slice = self.mid_scratch[step_ctx.token_offset : step_ctx.token_offset + x.shape[0]]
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
                elif self._has_step_event and self._step_event is not None:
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
                        ctrl_bytes = ctrl_view.numpy()[:async_transfer.HEADER_BYTES].tobytes()
                        if len(ctrl_bytes) >= async_transfer.HEADER_BYTES:
                            hdr = _read_control_header(ctrl_bytes)
                            retired_cmds = hdr.completed_cmds + hdr.canceled_cmds + hdr.rejected_cmds
                            if (
                                hdr.worker_state not in (async_transfer.STATE_IDLE, async_transfer.STATE_STOPPED)
                                or hdr.cmd_tail != hdr.cmd_head
                                or hdr.active_inflight != 0
                                or hdr.submitted_cmds != retired_cmds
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
