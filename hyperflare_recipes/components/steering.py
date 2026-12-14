# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-request projection steering with replicated write bases and optional input shards."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import TypeVar

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors import safe_open
from safetensors.torch import load as load_safetensors
import torch
import triton
import triton.language as tl

from .parallel import TensorParallelShard

T = TypeVar("T")

STEERING_PARAMETER = "steering_scale"
STEERING_BUFFER = "steering_scales"
MAX_SUBSPACE_RANK = 3

TEXT_FORWARD_GRAPH_KINDS: frozenset[str] = frozenset((
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
))


def bind_submission_parameters(inputs: dict[str, dict[str, dict]], parameters: dict[str, dict]) -> tuple[dict, ...]:
    """Bind the same FP32 submission buffers in every text forward, including resume."""
    bindings = {
        name: c.binding(name, p.CORE_PARAMETER, p.SUBMISSION_ROW, parameter=param["name"])
        for name, param in parameters.items()
    }
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs.update(bindings)
    return tuple(parameters.values())


def bind_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
    bank: bool = False,
    secondary: bool = False,
) -> tuple[dict, ...]:
    """Retain the scale-only contract unless the recipe supplies a profile bank."""
    if not enabled:
        return ()
    if secondary and not bank:
        raise ValueError("a secondary steering profile requires a bank")
    parameters = {}
    if bank:
        parameters["steering_profiles"] = c.core_parameter("steering_profile", -1.0)
    parameters[STEERING_BUFFER] = c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=1.0)
    if secondary:
        parameters["steering_profiles_2"] = c.core_parameter("steering_profile_2", -1.0)
        parameters["steering_scales_2"] = c.core_parameter("steering_scale_2", 0.0, minimum=0.0, maximum=1.0)
    return bind_submission_parameters(inputs, parameters)


def gather_token_selection(
    selectors: torch.Tensor, scales: torch.Tensor, request_rows: torch.Tensor,
    count: int, valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode integral FP32 core parameters to int32 IDs without rounding or clamping to another slot."""
    if (selectors.ndim != 1 or scales.shape != selectors.shape or not selectors.numel()
            or selectors.dtype != torch.float32 or scales.dtype != torch.float32
            or selectors.device != scales.device or request_rows.device != selectors.device):
        raise ValueError("selectors and scales must be matching nonempty FP32 submission vectors on the token device")
    if request_rows.ndim != 1 or request_rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("request_rows must be an integer vector")
    live = (request_rows >= 0) & (request_rows < selectors.numel())
    if valid_mask is not None:
        if valid_mask.shape != live.shape or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be a boolean vector matching request_rows")
        live = live & valid_mask
    rows = request_rows.clamp(0, selectors.numel() - 1)
    value = selectors.index_select(0, rows)
    finite_sel = torch.isfinite(value) & (value >= 0.0) & (value < count)
    ids = torch.where(finite_sel, value, -1.0).to(torch.int32)
    row_scales = scales.index_select(0, rows)
    live = live & finite_sel & (value == ids) & (ids >= 0) & (ids < count) & torch.isfinite(row_scales)
    return torch.where(live, ids, -1), torch.where(live, row_scales, 0.0)


@dataclass(frozen=True)
class SteeringTokenMetadata:
    profile: torch.Tensor
    scale: torch.Tensor
    profile_2: torch.Tensor | None = None
    scale_2: torch.Tensor | None = None


@dataclass(frozen=True)
class SteeringSubmissionInputs:
    """FP32 Helios inputs, gathered once per packed batch and shared across layers."""

    steering_profiles: torch.Tensor
    steering_scales: torch.Tensor
    steering_profiles_2: torch.Tensor | None = None
    steering_scales_2: torch.Tensor | None = None

    @classmethod
    def allocate(cls, capacity: int, device: torch.device, *, secondary: bool = False) -> SteeringSubmissionInputs:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("steering requires positive submission capacity")
        profiles = torch.full((capacity,), -1.0, dtype=torch.float32, device=device)
        scales = torch.zeros_like(profiles)
        if secondary:
            return cls(profiles, scales, torch.full_like(profiles, -1.0), torch.zeros_like(scales))
        return cls(profiles, scales)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in vars(self).items() if v is not None}

    def bind(self, inputs: dict[str, dict[str, dict]]) -> tuple[dict, ...]:
        return bind_steering_contract(inputs, enabled=True, bank=True, secondary=self.steering_profiles_2 is not None)

    def gather_token_metadata(self, request_rows: torch.Tensor, valid_mask: torch.Tensor | None = None) -> SteeringTokenMetadata:
        primary = gather_token_selection(self.steering_profiles, self.steering_scales, request_rows, 64, valid_mask)
        if self.steering_profiles_2 is None:
            return SteeringTokenMetadata(*primary)
        secondary = gather_token_selection(self.steering_profiles_2, self.steering_scales_2, request_rows, 64, valid_mask)
        return SteeringTokenMetadata(*primary, *secondary)


def gather_token_steering_scale(
    steering_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one submission-row FP32 steering scale per packed token row (0.0 on inactive rows)."""
    if steering_scales.ndim != 1 or steering_scales.dtype != torch.float32:
        raise ValueError("steering_scales must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if steering_scales.numel() == 0:
        return torch.zeros((request_rows.numel(), 1), dtype=torch.float32, device=request_rows.device)
    in_bounds = (request_rows >= 0) & (request_rows < steering_scales.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, steering_scales.numel() - 1))
    token_scales = torch.where(active, steering_scales[safe_rows], 0.0)
    return token_scales.unsqueeze(1)


def validate_sidecar_metadata(raw_metadata: Mapping[str, str] | None) -> dict[str, str]:
    """Validate optional safetensors header metadata fields for steering sidecars."""
    metadata = dict(raw_metadata or {})
    if "read_site" in metadata and metadata["read_site"] not in ("pre_o_proj", "post_o_proj"):
        raise ValueError("steering read_site must be pre_o_proj or post_o_proj")
    version = metadata.get("schema_version")
    if version is not None and version not in ("1", "2"):
        raise ValueError("steering schema_version must be '1' or '2'")
    fmt = metadata.get("format")
    if fmt is not None and fmt not in ("flare-runtime-steering-v1", "flare-runtime-steering-v2"):
        raise ValueError("steering format must be flare-runtime-steering-v1 or flare-runtime-steering-v2")
    if fmt == "flare-runtime-steering-v2" and version is not None and version != "2":
        raise ValueError("flare-runtime-steering-v2 requires schema_version '2'")
    if fmt == "flare-runtime-steering-v1" and version is not None and version != "1":
        raise ValueError("flare-runtime-steering-v1 requires schema_version '1'")
    return metadata


def load_sidecar_metadata(raw_bytes: bytes) -> dict[str, str]:
    """Read the header of the same safetensors image used for weights and identity."""
    header_size = int.from_bytes(raw_bytes[:8], "little")
    return validate_sidecar_metadata(json.loads(raw_bytes[8:8 + header_size]).get("__metadata__"))


def load_sidecar_layers(
    path: str | Path,
    key_re: re.Pattern[str],
    required_names: tuple[str, ...],
    validate_layer: Callable[[int, dict[str, torch.Tensor]], T],
    *,
    label: str,
    layer_count: int | None = None,
    optional_names: tuple[str, ...] = (),
    metadata: dict[str, str] | None = None,
) -> tuple[Mapping[int, T], bytes]:
    """Load, hash, structurally validate, and parse per-layer steering sidecar tensors."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).digest()
    tensors = load_safetensors(raw_bytes)
    if metadata is not None:
        metadata.update(load_sidecar_metadata(raw_bytes))
    layer_indices: set[int] = set()
    for key in tensors:
        match = key_re.match(key)
        if match is None:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {key!r}")
        layer_indices.add(int(match.group(1)))
    if not layer_indices:
        raise ValueError(f"{label} steering sidecar contains no layer entries")
    if layer_count is not None and max(layer_indices) >= layer_count:
        raise ValueError(f"steering sidecar names a layer outside the {label} decoder")
    expected = {
        f"layers.{layer}.{name}"
        for layer in layer_indices
        for name in required_names
    }
    if optional_names:
        allowed = expected | {f"layers.{layer}.{name}" for layer in layer_indices for name in optional_names}
        unexpected = tensors.keys() - allowed
        if unexpected:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {min(unexpected)!r}")
    if not expected.issubset(tensors) or (not optional_names and len(tensors) != len(expected)):
        missing = sorted(expected - set(tensors))
        raise ValueError(f"{label} steering sidecar is missing required tensors: {missing}")
    layers = {layer: validate_layer(layer, tensors) for layer in sorted(layer_indices)}
    return MappingProxyType(layers), digest


def _validate_values(condition: torch.Tensor, message: str) -> None:
    if _fixed_rows(condition):
        torch._assert_async(condition, message)
    elif not condition:
        raise ValueError(message)


def _finite_matrix(tensor, shape, name):
    if tensor.shape != shape or tensor.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name} must be FP32 or BF16 with shape {shape}")
    _validate_values(torch.isfinite(tensor).all(), f"{name} must be finite")


def _read_shard(read_basis: torch.Tensor, shard: TensorParallelShard | None):
    if not read_basis.ndim or read_basis.shape[-1] < 1:
        raise ValueError("read_basis must have positive input width")
    if shard is None:
        return read_basis
    start, end = shard.partition(read_basis.shape[-1])
    return read_basis[..., start:end]


@weight_container(("basis", "read_basis", "strength", "attention_gain_delta"))
@dataclass(frozen=True)
class LayerSteeringV2:
    """Replicated write directions and optional rank-local input directions for one layer."""

    basis: torch.Tensor
    strength: float | torch.Tensor
    read_basis: torch.Tensor | None = None
    attention_gain_delta: torch.Tensor | None = None
    read_site: str = "post_o_proj"

    @property
    def is_pre_o_proj(self) -> bool:
        return self.read_basis is not None and self.read_site == "pre_o_proj"


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecarV2:
    layers: Mapping[int, LayerSteeringV2]
    sha256: bytes

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, hidden_size: int,
             read_size: int | Callable[[int], int] | None = None,
             shard: TensorParallelShard | None = None, layer_count: int | None = None,
             label: str = "v2", allow_legacy_keys: bool = True) -> SteeringSidecarV2:
        """Validate full-width CPU weights before copying each rank's input slice."""
        metadata = {}
        effective = False

        def store(value):
            tensor = persistent_empty(value.shape, torch.float32, device).copy_(value, non_blocking=False)
            record_numeric_tensor(tensor)
            return tensor

        def parse(layer, tensors):
            nonlocal effective
            prefix = f"layers.{layer}."
            basis = tensors.get(prefix + "basis")
            direction = tensors.get(prefix + "direction")
            if (basis is None) == (direction is None):
                raise ValueError(f"layer {layer} requires exactly one of basis and direction")
            if direction is not None:
                _finite_matrix(direction, (hidden_size,), prefix + "direction")
                basis = direction.unsqueeze(0)
            elif basis.ndim != 2 or not 1 <= basis.shape[0] <= MAX_SUBSPACE_RANK:
                raise ValueError(f"{prefix}basis requires [R,H] with 1 <= rank <= {MAX_SUBSPACE_RANK}")
            rank = basis.shape[0]
            _finite_matrix(basis, (rank, hidden_size), prefix + "basis")
            basis = basis.float()
            norms = basis.norm(dim=1)
            nonzero = norms != 0
            if (direction is not None and not nonzero[0]) or (nonzero & ((norms - 1).abs() >= 2e-3)).any():
                raise ValueError(f"{prefix}basis rows must be zero or unit-norm")
            gram = basis @ basis.t()
            if (gram.fill_diagonal_(0).abs() >= 2e-3).any():
                raise ValueError(f"{prefix}basis rows must be orthogonal")

            strength = tensors.get(prefix + "strength")
            alpha = tensors.get(prefix + "alpha")
            if (strength is None) == (alpha is None):
                raise ValueError(f"layer {layer} requires exactly one of strength and alpha")
            strength = alpha if strength is None else strength
            if (strength.dtype != torch.float32 or strength.shape not in ((), (rank,))
                    or not torch.isfinite(strength).all() or (strength < 0).any()):
                raise ValueError(f"{prefix}strength must be a finite nonnegative FP32 scalar or [R]; "
                                 "negative-strength directions are invalid")
            if strength.ndim and (strength > 2.0).any():
                raise ValueError(f"{prefix}strength vector entries must be at most 2.0")
            if not nonzero.any() and (strength > 0).any():
                raise ValueError(f"layer {layer} has positive-strength directions with an all-zero basis")
            effective |= bool((nonzero & (strength > 0)).any())

            read = tensors.get(prefix + "read_basis")
            read_site = "post_o_proj"
            if read is not None:
                if direction is not None and read.ndim == 1:
                    read = read.unsqueeze(0)
                if read.ndim != 2 or read.shape[1] < 1:
                    raise ValueError(f"{prefix}read_basis requires [R,D] with positive input width")
                width = read.shape[1]
                read_site = metadata.get("read_site", "post_o_proj" if width == hidden_size else "pre_o_proj")
                expected_read = read_size(layer) if callable(read_size) else read_size
                expected_width = hidden_size if read_site == "post_o_proj" else expected_read
                if expected_width is not None and width != expected_width:
                    raise ValueError(f"{prefix}read_basis must match the full input width {expected_width} for {read_site}")
                _finite_matrix(read, (rank, width), prefix + "read_basis")
                if read_site == "pre_o_proj":
                    read = _read_shard(read, shard)
            gain = tensors.get(prefix + "attn_row_gain")
            if gain is not None:
                _finite_matrix(gain, (hidden_size,), prefix + "attn_row_gain")
            return LayerSteeringV2(
                basis=store(basis), strength=store(strength) if strength.ndim else float(strength),
                read_basis=None if read is None else store(read),
                attention_gain_delta=None if gain is None else store(gain.float() - 1.0), read_site=read_site,
            )

        required = ("basis", "strength")
        optional = ("read_basis",)
        if allow_legacy_keys:
            optional += (*required, "direction", "alpha", "attn_row_gain")
            required = ()
        layers, digest = load_sidecar_layers(
            path, re.compile(r"layers\.([0-9]+)\.([a-z_]+)\Z"), required, parse, label=label,
            layer_count=layer_count, optional_names=optional, metadata=metadata,
        )
        if not effective:
            raise ValueError(f"{label} steering sidecar requires at least one positive-strength layer with a unit basis")
        return cls(layers, digest)


def steer_layer_v2(output: torch.Tensor, layer_steering: LayerSteeringV2, token_scale: torch.Tensor, *,
                   read_input: torch.Tensor | None = None, inplace: bool = True) -> torch.Tensor:
    if layer_steering.read_basis is not None and not layer_steering.is_pre_o_proj and read_input is None:
        read_input = output
    return project_subspace_steering(
        output, layer_steering.basis, layer_steering.strength, token_scale,
        gain_delta=layer_steering.attention_gain_delta, read_input=read_input,
        read_basis=layer_steering.read_basis, inplace=inplace,
    )


@weight_container(("basis", "profile_ranks", "read_basis", "profile_strengths"))
class BasisBank:
    """One layer's persistent FP32 [profile, rank, hidden] orthonormal bases.

    A slot may be changed only after its readers drain and its cached prefixes
    are retired. Publish the replacement on all ranks before admitting it.
    """

    def __init__(self, basis: torch.Tensor, profile_ranks: torch.Tensor | None = None,
                 profile_names: tuple[str, ...] | None = None, *, read_basis: torch.Tensor | None = None,
                 profile_strengths: torch.Tensor | None = None, read_site: str | None = None,
                 device: torch.device | None = None):
        if basis.ndim != 3 or basis.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("expected FP32 or BF16 basis [P,R,H]")
        profiles, rank, hidden = basis.shape
        if not 1 <= profiles <= 64 or not 1 <= rank <= hidden:
            raise ValueError("basis requires 1 <= P <= 64 and 1 <= R <= H")
        if read_site is not None and read_site not in ("pre_o_proj", "post_o_proj"):
            raise ValueError("steering read_site must be pre_o_proj or post_o_proj")
        if profile_names is not None and (
            not isinstance(profile_names, (tuple, list)) or len(profile_names) != profiles
            or not all(isinstance(name, str) and name.strip() for name in profile_names)
            or len(set(profile_names)) != profiles
        ):
            raise ValueError("profile_names must give one unique nonempty name per profile")
        self.profile_names = None if profile_names is None else tuple(profile_names)
        if read_basis is not None:
            if read_basis.ndim != 3 or read_basis.shape[-1] < 1:
                raise ValueError("read_basis requires [P,R,D] with positive input width")
            _finite_matrix(read_basis, (profiles, rank, read_basis.shape[2]), "read_basis")
            resolved_site = ("post_o_proj" if read_basis.shape[2] == hidden else "pre_o_proj") if read_site is None else read_site
            if resolved_site == "post_o_proj" and read_basis.shape[2] != hidden:
                raise ValueError(f"read_basis must match hidden width {hidden} for post_o_proj")
            self.read_site = resolved_site
        else:
            self.read_site = "post_o_proj" if read_site is None else read_site
        if profile_strengths is not None:
            if profile_strengths.shape == (profiles,):
                profile_strengths = profile_strengths[:, None].expand(profiles, rank)
            _finite_matrix(profile_strengths, (profiles, rank), "profile_strengths")
        if profile_ranks is not None:
            if profile_ranks.shape != (profiles,) or profile_ranks.dtype not in (torch.int32, torch.int64):
                raise ValueError("profile_ranks must be an integer vector of length P")
            _validate_values(((profile_ranks >= 0) & (profile_ranks <= rank)).all(),
                             "profile_ranks must be in [0, R]")
            inactive = torch.arange(rank, device=basis.device) >= profile_ranks.to(basis.device)[:, None]
            basis = basis.masked_fill(inactive[..., None], 0.0)
            if read_basis is not None:
                read_basis = read_basis.masked_fill(inactive[..., None].to(read_basis.device), 0.0)
        vectors = basis.float()
        gram = vectors @ vectors.transpose(1, 2)
        expected = torch.eye(rank, device=basis.device)
        if profile_ranks is not None:
            expected = expected.masked_fill(inactive[..., None], 0.0)
        _validate_values(torch.isclose(gram, expected, atol=4e-3, rtol=0).all(),
                         "profile basis rows must be finite and orthonormal")
        target = basis.device if device is None else device
        self.basis = persistent_zeros(basis.shape, torch.float32, target).copy_(vectors)
        self.profile_ranks = persistent_zeros((profiles,), torch.int32, target)
        if profile_ranks is None:
            self.profile_ranks.fill_(rank)
        else:
            self.profile_ranks.copy_(profile_ranks)
        self.read_basis = None
        if read_basis is not None:
            self.read_basis = persistent_zeros(read_basis.shape, torch.float32, target).copy_(read_basis)
            record_numeric_tensor(self.read_basis)
        self.profile_strengths = persistent_zeros((profiles, rank), torch.float32, target)
        self._has_custom_strengths = profile_strengths is not None
        if profile_strengths is None:
            self.profile_strengths.fill_(1.0)
        else:
            self.profile_strengths.copy_(profile_strengths)
        record_numeric_tensor(self.basis)
        record_numeric_tensor(self.profile_ranks)
        record_numeric_tensor(self.profile_strengths)

    @property
    def is_pre_o_proj(self) -> bool:
        return self.read_basis is not None and self.read_site == "pre_o_proj"

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, layer: int | None = None,
             shard: TensorParallelShard | None = None) -> BasisBank:
        """Read profiles for one layer, partitioning only pre_o_proj input-space directions."""
        prefix = "" if layer is None else f"layers.{layer}."
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = validate_sidecar_metadata(file.metadata())
            names = metadata.get("profile_names")
            keys = file.keys()
            rank_key = prefix + "profile_ranks" if prefix + "profile_ranks" in keys else "profile_ranks"
            if prefix + "basis" not in keys:
                raise ValueError(f"steering bank is missing {prefix}basis")
            basis = file.get_tensor(prefix + "basis")
            single = basis.ndim == 2
            if single:
                basis = basis.unsqueeze(0)
            if basis.ndim != 3:
                raise ValueError("expected FP32 or BF16 basis [P,R,H]")
            profiles, rank, hidden = basis.shape
            read = None
            read_site = metadata.get("read_site")
            if prefix + "read_basis" in keys:
                read = file.get_tensor(prefix + "read_basis")
                if read.ndim == 2:
                    read = read.unsqueeze(0)
                if read.ndim != 3 or read.shape[-1] < 1:
                    raise ValueError("read_basis requires [P,R,D] with positive input width")
                read_site = metadata.get("read_site", "post_o_proj" if read.shape[-1] == hidden else "pre_o_proj")
                if read_site == "post_o_proj":
                    if read.shape[-1] != hidden:
                        raise ValueError(f"read_basis must match hidden width {hidden} for post_o_proj")
                else:
                    if shard is not None:
                        _validate_values(torch.isfinite(read).all(), "read_basis must be finite")
                    read = _read_shard(read, shard)
            strengths = None
            for key in (prefix + "profile_strengths", "profile_strengths", prefix + "strength", prefix + "alpha"):
                if key not in keys:
                    continue
                strengths = file.get_tensor(key)
                if strengths.ndim == 0:
                    strengths = strengths.expand(profiles, rank)
                elif strengths.shape == (rank,) and (profiles != rank or not key.endswith("profile_strengths")):
                    # A layer vector indexes directions; a profile vector indexes slots when P == R.
                    strengths = strengths.expand(profiles, rank)
                break
            return cls(basis, file.get_tensor(rank_key) if rank_key in keys else None,
                       None if names is None else json.loads(names), device=device,
                       read_basis=read, profile_strengths=strengths, read_site=read_site)

    def _check_profile(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < self.basis.shape[0]:
            raise ValueError("profile index outside the steering bank")

    @torch.no_grad()
    def load_profile(self, index: int, basis: torch.Tensor, *, read_basis: torch.Tensor | None = None,
                     strengths: torch.Tensor | float | None = None) -> None:
        """Validate a drained slot in full before replacing its graph-visible contents."""
        self._check_profile(index)
        _, rank, hidden = self.basis.shape
        if (basis.ndim != 2 or not 1 <= basis.shape[0] <= rank or basis.shape[1] != hidden
                or basis.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("profile must be an FP32 or BF16 [rank,H] matrix within bank capacity")
        vectors = basis.float()
        gram = vectors @ vectors.t()
        r = len(vectors)
        _validate_values(torch.isclose(gram, torch.eye(r, device=gram.device), atol=4e-3, rtol=0).all(),
                         "profile basis rows must be finite and orthonormal")
        if (read_basis is None) != (self.read_basis is None):
            raise ValueError("read_basis must match the bank's input-space layout")
        if read_basis is not None:
            _finite_matrix(read_basis, (r, self.read_basis.shape[2]), "read_basis")
        if isinstance(strengths, torch.Tensor):
            _finite_matrix(strengths, (r,), "strengths")
        elif strengths is not None and (not isinstance(strengths, (float, int))
                                        or not abs(strengths) <= torch.finfo(torch.float32).max):
            raise ValueError("strengths must be a finite scalar or vector of length rank")
        # A source view into any destination could be overwritten by an earlier copy.
        targets = (self.basis, self.profile_ranks, self.profile_strengths, self.read_basis)
        for src in (vectors, read_basis, strengths):
            if isinstance(src, torch.Tensor) and any(t is not None and torch._C._overlaps(t, src) for t in targets):
                raise ValueError("profile sources must not alias bank storage")
        self.basis[index, :r].copy_(vectors)
        self.basis[index, r:].zero_()
        if read_basis is not None:
            self.read_basis[index, :r].copy_(read_basis)
            self.read_basis[index, r:].zero_()
        if isinstance(strengths, torch.Tensor):
            self.profile_strengths[index, :r].copy_(strengths)
        else:
            self.profile_strengths[index, :r].fill_(1.0 if strengths is None else strengths)
        self.profile_strengths[index, r:].zero_()
        self._has_custom_strengths |= strengths is not None
        self.profile_ranks[index] = r

    def clear_profile(self, index: int) -> None:
        self._check_profile(index)
        self.profile_ranks[index] = 0
        self.basis[index].zero_()
        if self.read_basis is not None:
            self.read_basis[index].zero_()
        self.profile_strengths[index].zero_()

    def project(self, output: torch.Tensor, tokens: SteeringTokenMetadata, *, strength: float | torch.Tensor | None = None,
                gain_delta: torch.Tensor | None = None, read_input: torch.Tensor | None = None,
                inplace: bool = True) -> torch.Tensor:
        """Subtract both scaled projections of the original row before rounding once."""
        profiles, rank, hidden = self.basis.shape
        if (output.ndim != 2 or output.shape[1] != hidden or output.device != self.basis.device
                or output.stride(1) != 1 or (output.shape[0] > 1 and output.stride(0) < hidden)):
            raise ValueError("steering requires non-overlapping rows [M,H] on the bank device")
        if not output.is_floating_point():
            raise TypeError("steering requires floating point activations")
        if gain_delta is not None and (gain_delta.shape != (hidden,) or not gain_delta.is_contiguous()
                                      or gain_delta.dtype != torch.float32 or gain_delta.device != output.device):
            raise ValueError("gain_delta must be a contiguous FP32 vector of width H on the bank device")
        if self.read_basis is not None:
            _check_read_input(output, read_input, self.read_basis.shape[2], inplace)
            if read_input.stride(1) != 1:
                raise ValueError("bank read_input requires unit column stride")
        elif read_input is not None:
            raise ValueError("read_input requires a bank with read_basis")
        strength_tensor = strength if isinstance(strength, torch.Tensor) else None
        weights = self.profile_strengths
        if strength_tensor is not None:
            _check_strength(strength_tensor, rank, output.device)
            strength_scalar = 1.0
        else:
            strength_scalar = 1.0 if strength is None else float(strength)
            if strength_scalar == 0.0 and gain_delta is None:
                return output if inplace else output.clone()
        pairs = ((tokens.profile, tokens.scale),)
        if tokens.profile_2 is not None or tokens.scale_2 is not None:
            pairs += ((tokens.profile_2, tokens.scale_2),)
        for ids, scales in pairs:
            if (ids is None or scales is None or ids.dtype != torch.int32 or scales.dtype != torch.float32
                    or any(t.shape != (len(output),) or not t.is_contiguous() or t.device != output.device
                           for t in (ids, scales))):
                raise ValueError("each profile and scale pair requires contiguous int32[M] and FP32[M] vectors")
        if inplace:
            protected = [self.basis, self.profile_ranks, self.profile_strengths]
            if self.read_basis is not None:
                protected.append(self.read_basis)
            if gain_delta is not None:
                protected.append(gain_delta)
            if strength_tensor is not None:
                protected.append(strength_tensor)
            for ids, scales in pairs:
                protected.extend((ids, scales))
            check_projection_storage(output, tuple(protected),
                                     "in-place steering output must not overlap steering operands")
        out = output if inplace else output.clone(memory_format=torch.contiguous_format)
        if not len(out):
            return out
        if out.device.type == "cuda":
            block_r = triton.next_power_of_2(rank)
            block_d = min(1024, triton.next_power_of_2(hidden), max(1, 8192 // block_r))
            args = (out, self.basis, self.profile_ranks, tokens.profile, tokens.scale,
                    tokens.profile_2, tokens.scale_2, gain_delta)
            if self.read_basis is None and not self._has_custom_strengths and strength_scalar == 1.0 and strength_tensor is None:
                # Bind even unit weights so a drained profile can change strengths without recapture.
                torch.library.wrap_triton(_project_basis_bank_kernel)[(len(out),)](
                    *args, weights, out.stride(0),
                    P=profiles, R=rank, H=hidden, BLOCK_R=block_r, BLOCK_D=block_d,
                )
            else:
                width = hidden if read_input is None else read_input.shape[1]
                torch.library.wrap_triton(_project_basis_bank_asymmetric_kernel)[(len(out),)](
                    *args, read_input if read_input is not output else None, self.read_basis, weights,
                    strength_tensor, 0 if strength_tensor is None or strength_tensor.numel() == 1 else strength_tensor.stride(0),
                    strength_scalar, out.stride(0), 0 if read_input is None else read_input.stride(0),
                    P=profiles, R=rank, H=hidden, READ_DIM=width, BLOCK_R=block_r, BLOCK_D=block_d,
                    BLOCK_RD=min(1024, triton.next_power_of_2(width), max(1, 8192 // block_r)),
                )
            return out

        # Keep both reads independent of earlier profile updates, including when output is FP32.
        projected = output.float()
        src = projected if read_input is None or read_input is output else read_input.float()
        active = torch.zeros(len(out), dtype=torch.bool, device=out.device)
        gain_scale = 0.0
        offsets = torch.arange(rank, device=out.device)
        for ids, scales in pairs:
            slots = ids.clamp(0, profiles - 1)
            ranks = self.profile_ranks.index_select(0, slots)
            live = (ids >= 0) & (ids < profiles) & (scales != 0) & (ranks > 0)
            active = active | live
            write = self.basis.index_select(0, slots)
            read = write if self.read_basis is None else self.read_basis.index_select(0, slots)
            coeffs = torch.bmm(read, src.unsqueeze(2)).squeeze(2) * (scales[:, None] * strength_scalar)
            coeffs *= weights.index_select(0, slots)
            if strength_tensor is not None:
                coeffs *= strength_tensor
            coeffs = torch.where(live[:, None] & (offsets < ranks[:, None]), coeffs, 0.0)
            projected = projected - torch.bmm(coeffs.unsqueeze(1), write).squeeze(1)
            if gain_delta is not None:
                gain_scale = gain_scale + torch.where(live, scales, 0.0)
        if gain_delta is not None:
            projected = projected * (1.0 + gain_scale[:, None] * gain_delta)
        if _fixed_rows(output):
            return torch.where(active[:, None], projected.to(out.dtype), output, out=out)
        rows = torch.nonzero(active, as_tuple=True)[0]
        if rows.numel():
            out.index_copy_(0, rows, projected.index_select(0, rows).to(out.dtype))
        return out


@triton.jit
def _load_basis(Basis, profile, rank, offsets, cols, R: tl.constexpr, H: tl.constexpr):
    addr = (profile.to(tl.int64) * R + offsets[:, None]) * H + cols[None, :]
    return tl.load(Basis + addr, (offsets[:, None] < rank) & (cols[None, :] < H), other=0.0)


@triton.jit
def _project_basis_bank_kernel(
    Out, Basis, Ranks, Profile, Scale, Profile2, Scale2, Gain, strength, stride,
    P: tl.constexpr, R: tl.constexpr, H: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    if strength.dtype.is_ptr():
        _project_basis_bank_asymmetric_kernel(
            Out, Basis, Ranks, Profile, Scale, Profile2, Scale2, Gain, None, None, strength,
            None, 0, 1.0, stride, stride, P, R, H, H, BLOCK_R, BLOCK_D, BLOCK_D,
        )
    else:
        _project_basis_bank_asymmetric_kernel(
            Out, Basis, Ranks, Profile, Scale, Profile2, Scale2, Gain, None, None, None,
            None, 0, strength, stride, stride, P, R, H, H, BLOCK_R, BLOCK_D, BLOCK_D,
        )


@triton.jit
def _project_basis_bank_asymmetric_kernel(
    Out, Basis, Ranks, Profile, Scale, Profile2, Scale2, Gain, Read, ReadBasis, Strengths,
    StrengthTensor, strength_stride, strength, stride, read_stride,
    P: tl.constexpr, R: tl.constexpr, H: tl.constexpr, READ_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_RD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p0 = tl.load(Profile + row)
    s0 = tl.load(Scale + row)
    r0 = tl.load(Ranks + p0, (p0 >= 0) & (p0 < P) & (s0 != 0.0), other=0)
    p1 = tl.full((), 0, tl.int32)
    s1 = tl.full((), 0.0, tl.float32)
    r1 = tl.full((), 0, tl.int32)
    if Profile2 is not None:
        p1 = tl.load(Profile2 + row)
        s1 = tl.load(Scale2 + row)
        r1 = tl.load(Ranks + p1, (p1 >= 0) & (p1 < P) & (s1 != 0.0), other=0)
    if (r0 == 0) & (r1 == 0):
        return

    base = Out + row * stride
    if Read is None:
        src = base
    else:
        src = Read + row * read_stride
    if ReadBasis is None:
        read_b = Basis
    else:
        read_b = ReadBasis
    offsets = tl.arange(0, BLOCK_R)
    c0 = tl.full((BLOCK_R,), 0.0, tl.float32)
    c1 = tl.full((BLOCK_R,), 0.0, tl.float32)
    for start in range(0, READ_DIM, BLOCK_RD):
        cols = start + tl.arange(0, BLOCK_RD)
        x = tl.load(src + cols, cols < READ_DIM, other=0.0).to(tl.float32)
        if r0 > 0:
            c0 += tl.sum(x[None, :] * _load_basis(read_b, p0, r0, offsets, cols, R, READ_DIM), 1)
        if r1 > 0:
            c1 += tl.sum(x[None, :] * _load_basis(read_b, p1, r1, offsets, cols, R, READ_DIM), 1)
    alpha = tl.cast(strength, tl.float32)
    c0 *= s0 * alpha
    c1 *= s1 * alpha
    if Strengths is not None:
        c0 *= tl.load(Strengths + p0.to(tl.int64) * R + offsets, offsets < r0, other=0.0)
        if Profile2 is not None:
            c1 *= tl.load(Strengths + p1.to(tl.int64) * R + offsets, offsets < r1, other=0.0)
    if StrengthTensor is not None:
        c0 *= tl.load(StrengthTensor + offsets * strength_stride, offsets < r0, other=0.0)
        if Profile2 is not None:
            c1 *= tl.load(StrengthTensor + offsets * strength_stride, offsets < r1, other=0.0)
    gain_scale = tl.where(r0 > 0, s0, 0.0) + tl.where(r1 > 0, s1, 0.0)
    for start in range(0, H, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        x = tl.load(base + cols, cols < H, other=0.0).to(tl.float32)
        if r0 > 0:
            x -= tl.sum(c0[:, None] * _load_basis(Basis, p0, r0, offsets, cols, R, H), 0)
        if r1 > 0:
            x -= tl.sum(c1[:, None] * _load_basis(Basis, p1, r1, offsets, cols, R, H), 0)
        if Gain is not None:
            x *= 1.0 + gain_scale * tl.load(Gain + cols, cols < H, other=0.0)
        tl.store(base + cols, x, cols < H)


@triton.jit
def _project_asymmetric_subspace_steering_kernel(
    InPtr, OutPtr, BasisPtr, ReadPtr, ReadBasisPtr, GainPtr, ScalePtr, strength,
    in_row_stride, out_row_stride, basis_row_stride, read_row_stride, read_basis_row_stride,
    scale_row_stride, strength_stride,
    READ_DIM: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    HAS_STRENGTH_VEC: tl.constexpr, HAS_GAIN: tl.constexpr, BLOCK_RD: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
    out_base = OutPtr + row * out_row_stride
    if InPtr is None:
        in_base = out_base
    else:
        in_base = InPtr + row * in_row_stride
    if s == 0.0:
        if InPtr is not None:
            # Copy raw bits so the conversion path cannot quiet a NaN or change its payload.
            bits: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
            src = in_base.to(tl.pointer_type(bits))
            dst = out_base.to(tl.pointer_type(bits))
            for start in range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                tl.store(dst + cols, tl.load(src + cols, cols < HIDDEN, other=0), cols < HIDDEN)
        return

    # A program owns a whole row. Finish every dot product before overwriting any input.
    if ReadBasisPtr is not None:
        if ReadPtr is None:
            read_base = in_base
        else:
            read_base = ReadPtr + row * read_row_stride
        c0 = tl.full((), 0.0, tl.float32)
        c1 = tl.full((), 0.0, tl.float32)
        c2 = tl.full((), 0.0, tl.float32)
        for start in range(0, READ_DIM, BLOCK_RD):
            k = start + tl.arange(0, BLOCK_RD)
            mask = k < READ_DIM
            h = tl.load(read_base + k, mask, other=0.0).to(tl.float32)
            u = ReadBasisPtr + k
            c0 += tl.sum(h * tl.load(u, mask, other=0.0).to(tl.float32), 0)
            if RANK >= 2:
                c1 += tl.sum(h * tl.load(u + read_basis_row_stride, mask, other=0.0).to(tl.float32), 0)
            if RANK == 3:
                c2 += tl.sum(h * tl.load(u + 2 * read_basis_row_stride, mask, other=0.0).to(tl.float32), 0)
        if HAS_STRENGTH_VEC:
            c0 *= s * tl.load(strength).to(tl.float32)
            if RANK >= 2:
                c1 *= s * tl.load(strength + strength_stride).to(tl.float32)
            if RANK == 3:
                c2 *= s * tl.load(strength + 2 * strength_stride).to(tl.float32)
        else:
            alpha = s * tl.cast(strength, tl.float32)
            c0 *= alpha
            c1 *= alpha
            c2 *= alpha

    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        x = tl.load(in_base + cols, mask, other=0.0).to(tl.float32)
        if ReadBasisPtr is not None:
            b = BasisPtr + cols
            x -= c0 * tl.load(b, mask, other=0.0).to(tl.float32)
            if RANK >= 2:
                x -= c1 * tl.load(b + basis_row_stride, mask, other=0.0).to(tl.float32)
            if RANK == 3:
                x -= c2 * tl.load(b + 2 * basis_row_stride, mask, other=0.0).to(tl.float32)
        if HAS_GAIN:
            x *= 1.0 + s * tl.load(GainPtr + cols, mask, other=0.0).to(tl.float32)
        tl.store(out_base + cols, x, mask)


@triton.jit
def _project_subspace_steering_kernel(
    InPtr,
    OutPtr,
    BasisPtr,
    GainPtr,
    ScalePtr,
    StrengthPtr,
    strength,
    in_row_stride,
    out_row_stride,
    basis_row_stride,
    scale_row_stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HAS_STRENGTH: tl.constexpr,
    STRENGTH_IS_TENSOR: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    _project_asymmetric_subspace_steering_kernel(
        InPtr, OutPtr, BasisPtr, None, BasisPtr if HAS_STRENGTH else None, GainPtr, ScalePtr,
        StrengthPtr if STRENGTH_IS_TENSOR else strength,
        in_row_stride, out_row_stride, basis_row_stride, in_row_stride, basis_row_stride, scale_row_stride, 0,
        HIDDEN, HIDDEN, RANK, STRENGTH_IS_TENSOR, HAS_GAIN, BLOCK_D, BLOCK_D,
    )


def _fixed_rows(output: torch.Tensor) -> bool:
    return output.is_cuda or torch.compiler.is_compiling() or isinstance(output, torch._subclasses.FakeTensor)


@torch.compiler.allow_in_graph
def check_projection_storage(output: torch.Tensor, inputs: tuple[torch.Tensor, ...], message: str) -> None:
    # Dynamo cannot represent the Python bool returned by _overlaps. Check the bound
    # storage during tracing, before the mutating operation, without reading tensor data.
    if any(torch._C._overlaps(output, source) for source in inputs):
        raise ValueError(message)


def _check_read_input(output, read_input, width, inplace):
    if (read_input is None or read_input.shape != (output.shape[0], width) or width < 1
            or read_input.device != output.device or not read_input.is_floating_point()):
        raise ValueError("read_input must be floating point [M,D] matching read_basis on the output device")
    if inplace and read_input is not output:
        check_projection_storage(output, (read_input,),
                                 "in-place steering requires read_input not to overlap output unless they are identical")


def _check_strength(strength, rank, device):
    if strength.device != device:
        raise ValueError("subspace steering operands must reside on the same device as output")
    if strength.dtype != torch.float32 or strength.ndim != 1 or strength.shape[0] not in (1, rank):
        raise ValueError("strength must be an FP32[1] or FP32[R] tensor on the output device")


def _project_subspace_steering_torch(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
    inplace: bool = True,
) -> torch.Tensor:
    fixed = _fixed_rows(output)
    if fixed:
        # Capture requires a fixed row count. Keep the original FP32 input intact until selection.
        scale = token_scale
        projected = output.float()
    else:
        out = output if inplace else output.clone(memory_format=torch.contiguous_format)
        rows = torch.nonzero(token_scale[:, 0], as_tuple=True)[0]
        if not rows.numel():
            return out
        scale = token_scale.index_select(0, rows)
        projected = output.index_select(0, rows).float()
    if isinstance(strength, torch.Tensor) or strength != 0.0:
        basis = basis_2d.float()
        src = projected
        if read_input is not None and read_input is not output:
            src = (read_input if fixed else read_input.index_select(0, rows)).float()
        read = basis if read_basis is None else read_basis.float()
        coeffs = src @ read.t()
        projected = projected - (coeffs * (scale * strength)) @ basis
    if gain_delta is not None:
        projected = projected * (1.0 + scale * gain_delta.float())
    steered = projected.to(output.dtype)
    if fixed:
        return torch.where(scale != 0.0, steered, output, out=output if inplace else None)
    return out.index_copy_(0, rows, steered)


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor | BasisBank,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor | SteeringTokenMetadata,
    *,
    gain_delta: torch.Tensor | None = None,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Remove scaled projections from disposable activation rows, then apply optional gain.

    A layer strength can be bound as FP32[1] or FP32[R] to share a compiled forward
    across layers without specializing on its value. Use ``inplace=False`` if another
    consumer needs the original activations. Zero-scale rows retain their original bits,
    including signed zeros and NaN payloads.
    """
    if isinstance(basis, BasisBank):
        if not isinstance(token_scale, SteeringTokenMetadata):
            raise ValueError("a steering bank requires per-token profiles and scales")
        if read_basis is not None:
            raise ValueError("a steering bank owns its read_basis")
        return basis.project(output, token_scale, strength=strength, gain_delta=gain_delta,
                             read_input=read_input, inplace=inplace)
    if (read_input is None) != (read_basis is None):
        raise ValueError("read_input and read_basis must be supplied together")
    if not isinstance(token_scale, torch.Tensor):
        raise ValueError("single-profile steering requires a token scale tensor")
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if (output.ndim != 2 or basis_2d.ndim != 2 or not basis_2d.shape[0] or basis_2d.shape[1] != output.shape[1]
            or token_scale.shape != (output.shape[0], 1) or token_scale.dtype != torch.float32
            or (gain_delta is not None and gain_delta.shape != (output.shape[1],))):
        raise ValueError("expected output [M,H], basis [R,H], FP32 scale [M,1] and optional gain [H]")
    if inplace and len(output) > 1 and output.stride(0) < output.shape[1] * output.stride(1):
        raise ValueError("in-place steering requires non-overlapping output rows")
    if basis_2d.device != output.device or token_scale.device != output.device or (
        gain_delta is not None and gain_delta.device != output.device
    ):
        raise ValueError("subspace steering operands must reside on the same device as output")
    rank = basis_2d.shape[0]
    if read_basis is not None:
        if basis.ndim == 1 and read_basis.ndim == 1:
            read_basis = read_basis.unsqueeze(0)
        if (read_basis.ndim != 2 or read_basis.shape[0] != rank or not read_basis.is_floating_point()
                or read_basis.device != output.device):
            raise ValueError("read_basis must be floating point [R,D] on the output device")
        _check_read_input(output, read_input, read_basis.shape[1], inplace)
    tensor_strength = isinstance(strength, torch.Tensor)
    if tensor_strength:
        _check_strength(strength, rank, output.device)
    else:
        strength = float(strength)
        if strength == 0.0 and gain_delta is None:
            return output if inplace else output.clone()
    if inplace:
        protected = [basis_2d, token_scale]
        if read_basis is not None:
            protected.append(read_basis)
        if tensor_strength:
            protected.append(strength)
        if gain_delta is not None:
            protected.append(gain_delta)
        check_projection_storage(output, tuple(protected),
                                 "in-place steering output must not overlap steering operands")

    if (output.device.type == "cuda" and output.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and output.stride(1) == 1 and basis_2d.dtype == torch.float32 and basis_2d.stride(1) == 1
            and rank in (1, 2, 3)
            and (gain_delta is None or (gain_delta.dtype == torch.float32 and gain_delta.is_contiguous()))
            and (read_input is None or all(t.stride(1) == 1 and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
                                           for t in (read_input, read_basis)))):
        tokens, hidden = output.shape
        out = output if inplace else torch.empty_like(output, memory_format=torch.contiguous_format)
        if tokens == 0 or hidden == 0:
            return out
        block_d = min(1024, triton.next_power_of_2(hidden))
        num_warps = 8 if block_d >= 1024 else 4
        gain_ptr = basis_2d if gain_delta is None else gain_delta
        if read_input is None and (not tensor_strength or strength.numel() == 1):
            strength_ptr = strength if tensor_strength else basis_2d
            torch.library.wrap_triton(_project_subspace_steering_kernel)[(tokens,)](
                None if inplace else output, out, basis_2d, gain_ptr, token_scale,
                strength_ptr, 0.0 if tensor_strength else strength,
                output.stride(0), out.stride(0), basis_2d.stride(0), token_scale.stride(0),
                HIDDEN=hidden, RANK=rank, HAS_STRENGTH=tensor_strength or strength != 0.0,
                STRENGTH_IS_TENSOR=tensor_strength, HAS_GAIN=gain_delta is not None,
                BLOCK_D=block_d, num_warps=num_warps,
            )
        else:
            read = basis_2d if read_basis is None else read_basis
            width = read.shape[1]
            torch.library.wrap_triton(_project_asymmetric_subspace_steering_kernel)[(tokens,)](
                None if inplace else output, out, basis_2d, None if read_input is output else read_input,
                read if tensor_strength or strength != 0.0 else None, gain_ptr, token_scale, strength,
                output.stride(0), out.stride(0), basis_2d.stride(0), 0 if read_input is None else read_input.stride(0),
                read.stride(0), token_scale.stride(0),
                strength.stride(0) if tensor_strength and strength.numel() > 1 else 0,
                READ_DIM=width, HIDDEN=hidden, RANK=rank, HAS_STRENGTH_VEC=tensor_strength,
                HAS_GAIN=gain_delta is not None, BLOCK_RD=min(1024, triton.next_power_of_2(width)),
                BLOCK_D=block_d, num_warps=num_warps,
            )
        return out
    return _project_subspace_steering_torch(
        output, basis_2d, strength, token_scale, gain_delta=gain_delta,
        read_input=read_input, read_basis=read_basis, inplace=inplace,
    )


_SteeringSpec = LayerSteeringV2 | BasisBank | torch.Tensor | tuple[
    torch.Tensor, torch.Tensor | None, float | torch.Tensor, torch.Tensor | None,
]


def steer_pre_allreduce_partial(
    read_input: torch.Tensor, partial_output: torch.Tensor, basis: _SteeringSpec,
    token_scale: torch.Tensor | SteeringTokenMetadata, *, read_basis: torch.Tensor | None = None,
    strength: float | torch.Tensor = 1.0, gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Subtract the local input projection before SUM. Only the read direction is sharded."""
    if isinstance(basis, LayerSteeringV2):
        if basis.read_basis is not None and not basis.is_pre_o_proj:
            raise ValueError("post_o_proj read_basis requires the reduced output")
        return steer_layer_v2(partial_output, basis, token_scale,
                              read_input=read_input if basis.is_pre_o_proj else None)
    if isinstance(basis, tuple):
        basis, read_basis, strength, gain_delta = basis
    if isinstance(basis, BasisBank) and basis.read_basis is not None and not basis.is_pre_o_proj:
        raise ValueError("post_o_proj read_basis requires the reduced output")
    asymmetric = basis.read_basis is not None if isinstance(basis, BasisBank) else read_basis is not None
    return project_subspace_steering(
        partial_output, basis, strength, token_scale, gain_delta=gain_delta, read_basis=read_basis,
        read_input=read_input if asymmetric else None, inplace=True,
    )


class PreAllReduceSteeringHook:
    """Bind one local projection to the token metadata for a serialized forward."""

    def __init__(self, basis: _SteeringSpec, token_scale: torch.Tensor | SteeringTokenMetadata | None = None,
                 *, read_basis: torch.Tensor | None = None, strength: float | torch.Tensor = 1.0,
                 gain_delta: torch.Tensor | None = None):
        self.basis = basis
        self.read_basis = read_basis
        self.strength = strength
        self.gain_delta = gain_delta
        self.token_scale = token_scale

    def set_token_scale(self, token_scale: torch.Tensor | SteeringTokenMetadata) -> None:
        self.token_scale = token_scale

    def clear_token_scale(self) -> None:
        self.token_scale = None

    def __call__(self, read_input: torch.Tensor, partial_output: torch.Tensor,
                 token_scale: torch.Tensor | SteeringTokenMetadata | None = None) -> torch.Tensor:
        if token_scale is None:
            token_scale = self.token_scale
        if token_scale is None:
            raise ValueError("pre-reduction steering requires a token scale or profile metadata")
        return steer_pre_allreduce_partial(
            read_input, partial_output, self.basis, token_scale, read_basis=self.read_basis,
            strength=self.strength, gain_delta=self.gain_delta,
        )
