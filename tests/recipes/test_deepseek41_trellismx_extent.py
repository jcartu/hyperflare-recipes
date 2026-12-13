# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 expert preparation and P8 must slice the same global sign sequence."""

import hashlib

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from b12x.moe._shared.p8.p8_coupled_scales import validate_coupled_per_expert_v2_component
from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER
from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
from b12x.moe.fused_moe.trellismx_p8 import _packed_boundary, _record
from hyperflare_recipes.recipes.deepseek41.trellismx import load_trellismx_layer_payload, resolve_trellismx_source

from .test_deepseek41_trellismx import _write_synthetic_sidecar_dir


@pytest.mark.parametrize("world_size,rank,explicit_slice", [(2, 1, False), (3, 1, False), (6, 5, True), (1, 0, True)])
def test_trellismx_rank_boundary_matches_p8(tmp_path, world_size, rank, explicit_slice):
    directory, layers = _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=1, hidden=512, local_inter=1152)
    for tp2_rank, tensors in enumerate(layers[0]):
        path = directory / f"layer-000-rank-{tp2_rank}.safetensors"
        with safe_open(path, framework="pt") as reader:
            metadata = reader.metadata()
            payload = {name: tensors[name] for name in reader.keys()}
        # Draw zero is all ones and cannot distinguish two rank slices.
        payload["coupled_sign_draw_u8"].fill_(1)
        metadata.update(
            law="procedural-npk", alphabet="e4m3", compander_scale="2.0", scale="ue8m0-k32",
            pair_mix_multiplier=str(PAIR_MIX_MULTIPLIER), pair_mix_increment=str(PAIR_MIX_INCREMENT),
            rate_assignment_sha256=hashlib.sha256(payload["expert_rate_u8"].numpy()).hexdigest(),
            experts_k2="1", experts_p25="1", experts_k3="1", experts_k4="1",
        )
        if explicit_slice:
            metadata.update(slice_begin=str(tp2_rank * 1152), slice_end=str((tp2_rank + 1) * 1152),
                            intermediate_per_rank="1152")
        save_file(payload, path, metadata=metadata)

    source = resolve_trellismx_source(tmp_path, world_size=world_size, num_layers=1)
    tensors, metadata = load_trellismx_layer_payload(source, layer=0, rank=rank)
    local = 2304 // world_size
    runtime = validate_coupled_per_expert_v2_component(
        metadata, tensors, layer=0, rank=rank, experts=4, hidden=512, intermediate=local, world_size=world_size,
    )
    prepared = prepare_trellismx_experts(
        tensors, metadata, num_experts=4, hidden_size=512, intermediate_size=local,
        global_intermediate_size=2304, top_k=2, device="cpu",
    )
    assert torch.equal(_packed_boundary(_record(prepared)), runtime.packed)
