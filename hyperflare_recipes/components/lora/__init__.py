# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-engine-change multi-LoRA serving, DFlash2 draft LoRA, and tiered AsyncTransfer swapping."""

from .contract import (
    LORA_ADAPTER_BUFFER,
    LORA_ADAPTER_PARAM,
    LORA_SCALE_BUFFER,
    LORA_SCALE_PARAM,
    MAX_LORA_BLEND_SLOTS,
    bind_lora_contract,
    lora_adapter_buffer_name,
    lora_adapter_param_name,
    lora_scale_buffer_name,
    lora_scale_param_name,
    resolve_token_lora,
    resolve_token_lora_blend,
)
from .loader import (
    DRAFT_FC_LAYER,
    LoadedLoRAAdapter,
    LoadedLoRABank,
    LoRASiteSpec,
    PROJECTION_PARALLELISM,
    align_rank,
    build_dflash2_lora_sites,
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
    "DRAFT_FC_LAYER",
    "LORA_ADAPTER_BUFFER",
    "LORA_ADAPTER_PARAM",
    "LORA_SCALE_BUFFER",
    "LORA_SCALE_PARAM",
    "MAX_LORA_BLEND_SLOTS",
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
    "build_dflash2_lora_sites",
    "load_lora_bank",
    "lora_adapter_buffer_name",
    "lora_adapter_param_name",
    "lora_scale_buffer_name",
    "lora_scale_param_name",
    "pack_adapter_slab",
    "resolve_token_lora",
    "resolve_token_lora_blend",
    "shard_lora_pair",
    "write_lora_extents",
]
