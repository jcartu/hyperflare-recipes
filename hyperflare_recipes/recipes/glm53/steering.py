# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM attention steering before output reduction or on the reduced hidden rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

from hyperflare_recipes.components.block_fp8 import BlockFP8Projection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import (
    MAX_SUBSPACE_RANK as MAX_SUBSPACE_RANK,
    BasisBank,
    PreAllReduceSteeringHook,
    SteeringSidecarV2,
    SteeringTokenMetadata,
    project_subspace_steering,
)
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('basis', 'read_basis', 'strength'))
@dataclass(frozen=True)
class LayerSteering:
    strength: float | torch.Tensor
    basis: torch.Tensor | BasisBank
    read_basis: torch.Tensor | None = None
    read_site: str = "post_o_proj"

    @property
    def is_pre_o_proj(self) -> bool:
        bank = isinstance(self.basis, BasisBank)
        read = self.basis.read_basis if bank else self.read_basis
        site = self.basis.read_site if bank else self.read_site
        return read is not None and site == "pre_o_proj"

    def read_basis_for_projection(
        self, shard: TensorParallelShard | None, *, row_shard: bool, expected_width: int,
    ) -> torch.Tensor:
        """Keep the declared full weight alive for both head and token partitions."""
        read = self.read_basis
        if read is None:
            raise ValueError("GLM projection steering requires read_basis")
        if self.is_pre_o_proj and not row_shard and shard is not None and shard.world_size > 1:
            start, end = shard.partition(read.shape[1])
            # Triton takes the original row stride, so this view needs no separate weight storage.
            read = read[:, start:end]
        if read.shape[1] != expected_width or read.stride(1) != 1:
            raise ValueError(f"GLM read_basis requires width {expected_width} and unit column stride")
        return read

    def projection_hook(self, shard: TensorParallelShard | None, *, row_shard: bool, expected_width: int):
        if not self.is_pre_o_proj:
            return None
        if isinstance(self.basis, BasisBank):
            # Profile banks own their rank-local directions and replacement storage.
            if self.basis.read_basis.shape[-1] != expected_width:
                raise ValueError(f"GLM bank read_basis requires width {expected_width}")
            return PreAllReduceSteeringHook(self.basis, strength=self.strength)
        read = self.read_basis_for_projection(shard, row_shard=row_shard, expected_width=expected_width)
        return PreAllReduceSteeringHook(self.basis, read_basis=read, strength=self.strength)


@weight_container(('layers',))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        read_size = ((lambda idx: 16384 if idx % 4 == 3 else 8192)
                     if hidden_size == 4096 and (layer_count is None or layer_count == 45) else None)
        sidecar = SteeringSidecarV2.load(
            path, device, hidden_size=hidden_size, read_size=read_size, layer_count=layer_count,
            label="GLM-5.3", allow_legacy_keys=False,
        )
        layers = {
            index: LayerSteering(layer.strength, layer.basis, layer.read_basis, layer.read_site)
            for index, layer in sidecar.layers.items()
        }
        return cls(MappingProxyType(layers), sidecar.sha256)


def require_projection_scale(hook: PreAllReduceSteeringHook | None, token_scale) -> None:
    if hook is not None and token_scale is None:
        hook.clear_token_scale()
        raise ValueError("steering-enabled GLM layer requires per-token scale metadata")


def project_attention_output(projection, source, hook: PreAllReduceSteeringHook | None, token_scale, **kwargs):
    """Bind scales only for this projection, not across microbatches or graph boundaries."""
    if hook is None:
        return projection(source, **kwargs)
    require_projection_scale(hook, token_scale)
    # Block-FP8 projections have no inline hook. Their BF16 input is still live before reduction.
    if isinstance(projection, BlockFP8Projection):
        return hook(source, projection(source, **kwargs), token_scale)
    hook.set_token_scale(token_scale)
    try:
        return projection(source, **kwargs)
    finally:
        hook.clear_token_scale()


def steer_attention(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor | SteeringTokenMetadata,
    *, read_input: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read the reduced output for oblique hidden-space steering or the supplied projection input."""
    bank = isinstance(steering.basis, BasisBank)
    read = steering.basis.read_basis if bank else steering.read_basis
    if read is not None and not steering.is_pre_o_proj and read_input is None:
        read_input = output
    return project_subspace_steering(
        output, steering.basis, steering.strength, token_scale,
        read_input=read_input, read_basis=None if bank else steering.read_basis, inplace=output.is_cuda or bank,
    )
