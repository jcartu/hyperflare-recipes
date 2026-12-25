# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 steering on the post-MLP AttnRes mixture or running block sum."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
from pathlib import Path
import os
import re
from types import MappingProxyType
from typing import TYPE_CHECKING

from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    import torch

KIMI31_DEFAULT_LAYERS = 93
KIMI31_DEFAULT_HIDDEN_SIZE = 7168
KIMI31_MAX_SUBSPACE_RANK = 3
KIMI31_MAX_STRENGTH = 4.0
KIMI31_UNIT_NORM_TOL = 2e-3
KIMI31_ORTHO_TOL = 2e-3
KIMI31_MAX_HEADER_BYTES = 64 << 20
KIMI31_SUPPORTED_FORMATS = ("flare-runtime-steering-v1", "flare-runtime-steering-v2", "flare-runtime-steering-v3")

_KEY = re.compile(r"^layers\.([0-9]+)\.([a-z_]+)\Z")
_GATE = {"gate_probe", "gate_tau", "gate_temp"}
_FIELDS = {"basis", "strength", "read_basis"} | _GATE


def _sidecar_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"steering sidecar is not a file: {path}")
    return path


def steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    if path is None:
        return None
    with _sidecar_file(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in steering sidecar header")
    return fields


def _read_header(stream, size, layer_count, hidden_size):
    length = int.from_bytes(stream.read(8), "little")
    if not 0 < length <= min(KIMI31_MAX_HEADER_BYTES, size - 8):
        raise ValueError("invalid or truncated steering sidecar header size")
    try:
        entries = json.loads(stream.read(length).decode("utf-8"), object_pairs_hook=_unique_fields)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("steering sidecar header must be UTF-8 JSON") from exc
    if not isinstance(entries, dict):
        raise ValueError("steering sidecar header must be a JSON object")
    metadata = entries.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("steering sidecar __metadata__ must be a string mapping")
    fmt = metadata.get("format")
    version = metadata.get("schema_version")
    if fmt is not None and fmt not in KIMI31_SUPPORTED_FORMATS:
        raise ValueError(f"unsupported steering sidecar format: {fmt!r}")
    if version is not None and (version not in ("1", "2", "3") or (fmt and fmt != f"flare-runtime-steering-v{version}")):
        raise ValueError("invalid steering schema_version or mismatch with format")
    if metadata.get("read_site", "post_attn_res_mix") not in ("post_attn_res_mix", "post_mlp_residual"):
        raise ValueError("Kimi K3.1 steering read_site must be post_attn_res_mix or post_mlp_residual")
    if metadata.get("gate_mode", "soft") not in ("soft", "hard"):
        raise ValueError("steering gate_mode must be 'soft' or 'hard'")
    if metadata.get("gate_latch", "true") not in ("true", "false"):
        raise ValueError("steering gate_latch must be 'true' or 'false'")

    layers: dict[int, dict[str, str]] = {}
    spans = []
    for key, desc in entries.items():
        match = _KEY.match(key)
        if match is None or match[2] not in _FIELDS:
            raise ValueError(f"unexpected steering tensor key: {key!r}")
        index, name = int(match[1]), match[2]
        if layer_count is not None and index >= layer_count:
            raise ValueError(f"steering layer {index} outside the {layer_count}-layer decoder")
        fields = layers.setdefault(index, {})
        if name in fields:
            raise ValueError(f"duplicate steering tensor for layers.{index}.{name}")
        fields[name] = key
        if not isinstance(desc, dict) or desc.get("dtype") not in ("F32", "BF16"):
            raise ValueError(f"{key} must be FP32 or BF16")
        shape, offsets = desc.get("shape"), desc.get("data_offsets")
        if not isinstance(shape, list) or len(shape) > 2 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError(f"invalid shape for {key}")
        itemsize = 4 if desc["dtype"] == "F32" else 2
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * itemsize):
            raise ValueError(f"invalid data_offsets for {key}")
        spans.append(offsets)
    if not layers:
        raise ValueError("steering sidecar contains no layer entries")
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError("steering sidecar data_offsets must cover the payload without overlaps or holes")
        end = stop
    if end != size - 8 - length:
        raise ValueError("steering sidecar data_offsets do not match the payload size")

    for index, fields in layers.items():
        if not {"basis", "strength"} <= fields.keys():
            raise ValueError(f"layers.{index} requires both basis and strength")
        if _GATE.intersection(fields) and not _GATE <= fields.keys():
            raise ValueError(f"layers.{index} requires gate_probe, gate_tau and gate_temp together")
        shape = entries[fields["basis"]]["shape"]
        if len(shape) != 2 or not 1 <= shape[0] <= KIMI31_MAX_SUBSPACE_RANK:
            raise ValueError(f"layers.{index}.basis requires shape [R,H] with rank 1 to {KIMI31_MAX_SUBSPACE_RANK}")
        rank, width = shape
        if hidden_size is None:
            hidden_size = width
        if width != hidden_size:
            raise ValueError(f"layers.{index}.basis requires hidden size {hidden_size}")
        if entries[fields["strength"]]["shape"] not in ([], [rank]):
            raise ValueError(f"layers.{index}.strength must be a scalar or [{rank}]")
        for name, expected in (("read_basis", shape), ("gate_probe", [width]), ("gate_tau", []), ("gate_temp", [])):
            if name in fields and entries[fields[name]]["shape"] != expected:
                raise ValueError(f"layers.{index}.{name} requires shape {expected}")
    # Scalar strengths and thresholds are Python constants. All vectors and matrices persist as FP32.
    weight_bytes = 4 * sum(math.prod(desc["shape"]) for desc in entries.values() if desc["shape"])
    return metadata, layers, weight_bytes


def inspect_kimi31_sidecar_path(path: str | Path, *, layer_count: int | None = None,
                                hidden_size: int | None = None) -> tuple[str, int]:
    """Validate layout, count replicated weight bytes, and hash the same open file descriptor."""
    path = _sidecar_file(path)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _, _, weight_bytes = _read_header(stream, size, layer_count, hidden_size)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, weight_bytes


def validate_kimi31_sidecar_path(path: str | Path, *, layer_count: int | None = None,
                                  hidden_size: int | None = None) -> int:
    """Validate the layout and count replicated weight bytes without importing torch or reading payloads."""
    path = _sidecar_file(path)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _, _, weight_bytes = _read_header(stream, size, layer_count, hidden_size)
    return weight_bytes


@weight_container(("basis", "read_basis", "strength", "gate_probe"))
@dataclass(frozen=True)
class Kimi31LayerSteering:
    basis: torch.Tensor
    strength: float | torch.Tensor
    read_basis: torch.Tensor | None = None
    gate_probe: torch.Tensor | None = None
    gate_tau: float | None = None
    gate_temp: float | None = None


@weight_container(("layers",))
@dataclass(frozen=True)
class Kimi31SteeringSidecar:
    layers: Mapping[int, Kimi31LayerSteering]
    sha256: bytes
    gate_latch: bool = True
    read_site: str = "post_attn_res_mix"
    gate_mode: str = "soft"

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str, *, hidden_size: int = KIMI31_DEFAULT_HIDDEN_SIZE,
             layer_count: int = KIMI31_DEFAULT_LAYERS) -> Kimi31SteeringSidecar:
        """Validate a single file image on CPU before allocating any replicated weights."""
        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        from safetensors import SafetensorError
        from safetensors.torch import load

        raw = _sidecar_file(path).read_bytes()
        metadata, groups, _ = _read_header(io.BytesIO(raw), len(raw), layer_count, hidden_size)
        try:
            tensors = load(raw)
        except SafetensorError as exc:
            raise ValueError("invalid steering safetensors file") from exc
        layers = {}
        active = False
        for index, fields in sorted(groups.items()):
            values = {name: tensors[key].float() for name, key in fields.items()}
            for name, tensor in values.items():
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"layers.{index}.{name} must be finite")
            basis, strength = values["basis"], values["strength"]
            nonzero = (basis != 0).any(dim=1)
            if (nonzero & ((basis.norm(dim=1) - 1).abs() >= KIMI31_UNIT_NORM_TOL)).any():
                raise ValueError(f"layers.{index}.basis rows must be zero or unit-norm")
            if ((basis @ basis.T).fill_diagonal_(0).abs() >= KIMI31_ORTHO_TOL).any():
                raise ValueError(f"layers.{index}.basis rows must be orthogonal")
            if ((strength < 0) | (strength > KIMI31_MAX_STRENGTH)).any():
                raise ValueError(f"layers.{index}.strength must be in [0, {KIMI31_MAX_STRENGTH}]")
            if (~nonzero & (strength > 0)).any():
                raise ValueError(f"layers.{index} has positive strength on a zero basis row")
            read = values.get("read_basis")
            directions = nonzero & (strength > 0)
            if read is not None:
                directions &= (read != 0).any(dim=1)
            active |= bool(directions.any())
            probe = values.get("gate_probe")
            tau = temp = None
            if probe is not None:
                if abs(float(probe.norm()) - 1) >= KIMI31_UNIT_NORM_TOL:
                    raise ValueError(f"layers.{index}.gate_probe must be unit-norm")
                tau, temp = float(values["gate_tau"]), float(values["gate_temp"])
                if temp <= 0:
                    raise ValueError(f"layers.{index}.gate_temp must be positive")
            layers[index] = Kimi31LayerSteering(basis, strength if strength.ndim else float(strength),
                                                read, probe, tau, temp)
        if not active:
            raise ValueError("steering sidecar requires at least one active direction")

        def persist(value):
            if not isinstance(value, torch.Tensor):
                return value
            tensor = persistent_empty(value.shape, torch.float32, device).copy_(value)
            record_numeric_tensor(tensor)
            return tensor

        for index, layer in layers.items():
            layers[index] = replace(layer, basis=persist(layer.basis), strength=persist(layer.strength),
                                    read_basis=persist(layer.read_basis), gate_probe=persist(layer.gate_probe))
        return cls(MappingProxyType(layers), hashlib.sha256(raw).digest(),
                   gate_latch=metadata.get("gate_latch", "true") == "true",
                   read_site=metadata.get("read_site", "post_attn_res_mix"),
                   gate_mode=metadata.get("gate_mode", "soft"))


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    import torch

    x = x.to(torch.float32)
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(eps))


def compute_layer_gate(residual: torch.Tensor, steering: Kimi31LayerSteering | None,
                       gate_state: torch.Tensor | None, *, latch: bool, normalize_eps: float | None = None,
                       gate_mode: str = "soft") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Latch probe responses across depth, never across token rows or draft columns."""
    import torch

    if gate_mode not in ("soft", "hard"):
        raise ValueError("steering gate_mode must be 'soft' or 'hard'")
    if steering is None or steering.gate_probe is None:
        return (gate_state if latch else None), gate_state
    if steering.gate_tau is None or steering.gate_temp is None or steering.gate_temp <= 0:
        raise ValueError("a steering probe requires gate_tau and positive gate_temp")
    probe_in = residual.float() if normalize_eps is None else _normalize(residual, normalize_eps)
    projection = torch.matmul(probe_in, steering.gate_probe).unsqueeze(-1)
    if gate_mode == "hard":
        gate = (projection >= float(steering.gate_tau)).to(torch.float32)
    else:
        gate = torch.sigmoid((projection - float(steering.gate_tau)) / float(steering.gate_temp))
    if not latch:
        return gate, gate_state
    if gate_state is not None:
        if gate_state.shape != gate.shape:
            raise ValueError("latched steering gate must have shape [tokens, 1]")
        gate = torch.maximum(gate_state, gate)
    return gate, gate


def effective_layer_scale(token_scale: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    """Keep disabled rows exactly zero even if the probe response is NaN."""
    import torch

    if gate is None:
        return token_scale
    if gate.shape not in ((token_scale.shape[0],), (token_scale.shape[0], 1)):
        raise ValueError("steering gate must have one value per token")
    gate = gate.view_as(token_scale)
    return torch.where(token_scale == 0, token_scale, torch.where(gate == 0, gate, token_scale * gate))


def _project(residual, steering, token_scale, gate_state, *, latch, gate_mode, normalize_eps, inplace):
    from hyperflare_recipes.components.steering import project_subspace_steering

    gate, state = compute_layer_gate(residual, steering, gate_state, latch=latch, normalize_eps=normalize_eps,
                                     gate_mode=gate_mode)
    scale = effective_layer_scale(token_scale, gate)
    if scale.ndim == 1:
        scale = scale.unsqueeze(1)
    steered = project_subspace_steering(
        residual, steering.basis, steering.strength, scale,
        read_input=residual if steering.read_basis is not None else None, read_basis=steering.read_basis,
        inplace=inplace,
    )
    return steered, scale, state


def steer_residual(residual: torch.Tensor, steering: Kimi31LayerSteering | None, token_scale: torch.Tensor | None,
                   gate_state: torch.Tensor | None = None, *, latch: bool = True,
                   gate_mode: str = "soft", inplace: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project the reduced BF16 block sum using the same rows for the probe and read basis."""
    if steering is None:
        return residual, gate_state
    if token_scale is None:
        raise ValueError("Kimi K3.1 steering requires per-token steering_scale")
    steered, _, state = _project(residual, steering, token_scale, gate_state, latch=latch, gate_mode=gate_mode,
                                 normalize_eps=None, inplace=inplace)
    return steered, state


def steer_attnres_mixture(raw_mixed: torch.Tensor, unsteered_output: torch.Tensor, norm: torch.Tensor, *,
                          eps: float, output_eps: float, steering: Kimi31LayerSteering, token_scale: torch.Tensor,
                          gate_state: torch.Tensor | None = None, latch: bool = True,
                          gate_mode: str = "soft") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Project the raw mixture without feeding the correction back into the block history."""
    import torch

    mixed, scale, state = _project(raw_mixed, steering, token_scale, gate_state, latch=latch, gate_mode=gate_mode,
                                   normalize_eps=eps, inplace=False)
    # Match AttnRes rounding before the gain. Disabled rows retain the reducer's own rounding.
    normalized = _normalize(mixed, output_eps).to(raw_mixed.dtype)
    output = (norm.float() * normalized.float()).to(unsteered_output.dtype)
    active = scale != 0.0
    return torch.where(active, output, unsteered_output), torch.where(active, mixed, raw_mixed), state
