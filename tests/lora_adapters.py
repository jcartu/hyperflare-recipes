# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small PEFT inputs for adapter loading and recipe planning tests."""

import json
from pathlib import Path

from safetensors.torch import save_file
import torch


def write_peft_adapter(
    root: Path,
    *,
    rank: int,
    alpha: float,
    tensors: dict[str, torch.Tensor],
    use_rslora: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "target_modules": ["q_proj", "o_proj", "gate_proj", "down_proj"],
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return root


def write_q_proj_adapters(root: Path, count: int) -> tuple[str, ...]:
    tensors = {"layers.0.self_attn.q_proj.lora_A.weight": torch.ones(1, 8),
               "layers.0.self_attn.q_proj.lora_B.weight": torch.ones(8, 1)}
    return tuple(str(write_peft_adapter(root / str(i), rank=1, alpha=i + 1, tensors=tensors))
                 for i in range(count))
