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


def trace_lora_worker_payload(payload, device, options, path, num_threads, grad_enabled, extra_roots=()):
    from ignition.preparation.device_binding import bind_device
    from ignition.preparation.forward_metadata import loads
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.proxy_tensor import make_fx

    with bind_device(device):
        prepare = loads(payload)
    rt = prepare.func.__self__
    assert isinstance(rt.control_tensor, FakeTensor) and isinstance(rt.device_pool, FakeTensor)

    def project(adapters, scales, requests, live):
        ctx = prepare.func(adapters, scales, requests, live)
        x = scales.new_zeros((requests.numel(), 8), dtype=torch.bfloat16)
        return rt.apply_projection(ctx, 0, "self_attn.q_proj", x, x.clone())

    traced = make_fx(project)(*prepare.args)
    resident, = traced.graph.find_nodes(op="call_function", target=torch.ops.flare_lora.ensure_resident.default)
    projection, = traced.graph.find_nodes(op="call_function", target=torch.ops.flare_lora.apply_add.default)
    assert getattr(traced, projection.args[3].target) is getattr(traced, resident.args[3].target)
    assert rt.control_region is None, f"worker received preparation mapping at {rt.control_region.address}"
    assert rt._ephemeral_extents_dir is None
