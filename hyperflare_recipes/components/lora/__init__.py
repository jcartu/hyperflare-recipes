# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-engine-change multi-LoRA serving and tiered AsyncTransfer VRAM swapping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hyperflare_recipes.lora_parameters import LoRAParameters

if TYPE_CHECKING:
    from .contract import (
        LORA_ADAPTER_BUFFER,
        LORA_ADAPTER_PARAM,
        LORA_SCALE_BUFFER,
        LORA_SCALE_PARAM,
        bind_lora_contract,
        resolve_token_lora,
    )
    from .loader import (
        PROJECTION_PARALLELISM,
        LoadedLoRAAdapter,
        LoadedLoRABank,
        LoRASiteSpec,
        align_rank,
        load_lora_bank,
        shard_lora_pair,
    )
    from .packer import (
        ALIGN_256,
        ALIGN_4K,
        LoRASiteOffsets,
        LoRASlabLayout,
        pack_adapter_slab,
        write_lora_extents,
    )
    from .runtime import DIR_META_LEN, LoRARuntime, LoRAStepContext

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALIGN_256": (".packer", "ALIGN_256"),
    "ALIGN_4K": (".packer", "ALIGN_4K"),
    "DIR_META_LEN": (".runtime", "DIR_META_LEN"),
    "LORA_ADAPTER_BUFFER": (".contract", "LORA_ADAPTER_BUFFER"),
    "LORA_ADAPTER_PARAM": (".contract", "LORA_ADAPTER_PARAM"),
    "LORA_SCALE_BUFFER": (".contract", "LORA_SCALE_BUFFER"),
    "LORA_SCALE_PARAM": (".contract", "LORA_SCALE_PARAM"),
    "LoadedLoRAAdapter": (".loader", "LoadedLoRAAdapter"),
    "LoadedLoRABank": (".loader", "LoadedLoRABank"),
    "LoRARuntime": (".runtime", "LoRARuntime"),
    "LoRASiteOffsets": (".packer", "LoRASiteOffsets"),
    "LoRASiteSpec": (".loader", "LoRASiteSpec"),
    "LoRASlabLayout": (".packer", "LoRASlabLayout"),
    "LoRAStepContext": (".runtime", "LoRAStepContext"),
    "PROJECTION_PARALLELISM": (".loader", "PROJECTION_PARALLELISM"),
    "align_rank": (".loader", "align_rank"),
    "bind_lora_contract": (".contract", "bind_lora_contract"),
    "load_lora_bank": (".loader", "load_lora_bank"),
    "pack_adapter_slab": (".packer", "pack_adapter_slab"),
    "resolve_token_lora": (".contract", "resolve_token_lora"),
    "shard_lora_pair": (".loader", "shard_lora_pair"),
    "write_lora_extents": (".packer", "write_lora_extents"),
}

__all__ = [
    "ALIGN_256",
    "ALIGN_4K",
    "DIR_META_LEN",
    "LORA_ADAPTER_BUFFER",
    "LORA_ADAPTER_PARAM",
    "LORA_SCALE_BUFFER",
    "LORA_SCALE_PARAM",
    "LoadedLoRAAdapter",
    "LoadedLoRABank",
    "LoRAParameters",
    "LoRARuntime",
    "LoRASiteOffsets",
    "LoRASiteSpec",
    "LoRASlabLayout",
    "LoRAStepContext",
    "PROJECTION_PARALLELISM",
    "align_rank",
    "bind_lora_contract",
    "load_lora_bank",
    "pack_adapter_slab",
    "resolve_token_lora",
    "shard_lora_pair",
    "write_lora_extents",
]


def __dir__() -> list[str]:
    return sorted(__all__)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    mod = import_module(target[0], __name__)
    val = getattr(mod, target[1])
    globals()[name] = val
    return val
