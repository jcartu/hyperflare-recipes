# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-engine-change multi-LoRA serving and tiered AsyncTransfer VRAM swapping."""

from .contract import (
    LORA_ADAPTER_BUFFER,
    LORA_ADAPTER_PARAM,
    LORA_SCALE_BUFFER,
    LORA_SCALE_PARAM,
    bind_lora_contract,
    resolve_token_lora,
)
from .loader import (
    LoadedLoRAAdapter,
    LoadedLoRABank,
    LoRASiteSpec,
    PROJECTION_PARALLELISM,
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
from hyperflare_recipes.lora_parameters import LoRAParameters
from .runtime import DIR_META_LEN, LoRARuntime, LoRAStepContext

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
