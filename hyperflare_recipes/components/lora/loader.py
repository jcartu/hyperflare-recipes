# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standard PEFT/HuggingFace LoRA adapter loader with TP-correct sharding and rank padding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

from safetensors.torch import load as load_safetensors
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.lora_parameters import member_digest

MAX_PAD_RANK = 2048

PROJECTION_PARALLELISM: Mapping[str, str] = {
    "self_attn.q_proj": "column",
    "self_attn.k_proj": "column",
    "self_attn.v_proj": "column",
    "self_attn.o_proj": "row",
    "self_attn.q_a_proj": "replicated",
    "self_attn.kv_a_proj_with_mqa": "replicated",
    "self_attn.q_b_proj": "column",
    "linear_attn.in_proj_qkv": "column",
    "linear_attn.in_proj_z": "column",
    "linear_attn.out_proj": "row",
    "mlp.gate_proj": "column",
    "mlp.up_proj": "column",
    "mlp.down_proj": "row",
    "mlp.shared_expert.gate_proj": "column",
    "mlp.shared_expert.up_proj": "column",
    "mlp.shared_expert.down_proj": "row",
    "mlp.shared_experts.gate_proj": "column",
    "mlp.shared_experts.up_proj": "column",
    "mlp.shared_experts.down_proj": "row",
}

_MODULE_PATTERN = "|".join(re.escape(name) for name in PROJECTION_PARALLELISM)
_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
    rf"layers\.([0-9]+)\.({_MODULE_PATTERN}|mlp\.experts\.[0-9]+\.(?:gate_proj|up_proj|down_proj))\."
    r"(lora_A|lora_B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)


def align_rank(rank: int, alignment: int = 16) -> int:
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    return ((int(rank) + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class LoRASiteSpec:
    """One LoRA injection site (layer, module) with rank-local [in_features, out_features]."""

    layer: int
    module: str
    in_features: int
    out_features: int
    full_in_features: int
    full_out_features: int
    parallelism: str
    shard_range: tuple[int, int] | None = None
    padded_shard_alignment: int | None = None

    def feature_range(self, shard: TensorParallelShard, extent: int) -> tuple[int, int]:
        """Return the physical feature interval; only padded partitions may exceed the checkpoint."""
        if self.shard_range is not None:
            lo, hi = self.shard_range
            if self.padded_shard_alignment is not None or not 0 <= lo < hi <= extent:
                raise ValueError(f"invalid explicit LoRA shard range {self.shard_range} for {self.module}")
            return lo, hi
        if self.padded_shard_alignment is not None:
            return shard.padded_partition(extent, alignment=self.padded_shard_alignment)
        return shard.partition(extent)

    @property
    def key(self) -> tuple[int, str]:
        return (self.layer, self.module)


@dataclass(frozen=True)
class LoadedLoRAAdapter:
    """Validated, TP-sharded, rank-padded BF16 LoRA weights for one adapter."""

    adapter_id: int
    name: str
    path: Path
    rank: int
    lora_alpha: float
    scaling: float
    sha256: str
    weights: Mapping[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class LoadedLoRABank:
    """Collection of 1..N LoRA adapters normalized to a uniform site table and pad_rank."""

    adapters: tuple[LoadedLoRAAdapter, ...]
    sites: tuple[LoRASiteSpec, ...]
    max_rank: int
    pad_rank: int
    bank_sha256: str

    @property
    def num_adapters(self) -> int:
        return len(self.adapters)


def _parse_adapter_config(cfg_bytes: bytes, cfg_path: Path) -> tuple[int, float, float, bool]:
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    peft_type = str(cfg.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise ValueError(f"unsupported PEFT type {peft_type!r} in {cfg_path}; expected 'LORA'")
    r = cfg.get("r")
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0 or r > MAX_PAD_RANK:
        raise ValueError(f"invalid LoRA rank r={r!r} in {cfg_path} (expected 1..{MAX_PAD_RANK})")
    if cfg.get("rank_pattern"):
        raise ValueError(f"per-module rank_pattern is not supported in {cfg_path}")
    if cfg.get("alpha_pattern"):
        raise ValueError(f"per-module alpha_pattern is not supported in {cfg_path}")
    if cfg.get("use_dora"):
        raise ValueError(f"DoRA (use_dora=true) is not supported in {cfg_path}")
    if cfg.get("lora_bias") not in (None, False, "none", ""):
        raise ValueError(f"lora_bias={cfg.get('lora_bias')!r} is not supported in {cfg_path}")
    if cfg.get("loftq_config"):
        raise ValueError(f"loftq_config is not supported in {cfg_path}")
    if cfg.get("megatron_config"):
        raise ValueError(f"megatron_config is not supported in {cfg_path}")
    if cfg.get("alora_invocation_tokens"):
        raise ValueError(f"activated LoRA (alora_invocation_tokens) is not supported in {cfg_path}")
    if cfg.get("layer_replication"):
        raise ValueError(f"PEFT layer_replication is not supported in {cfg_path}")
    init_weights = cfg.get("init_lora_weights", True)
    allowed_init = (
        init_weights is None
        or isinstance(init_weights, bool)
        or (isinstance(init_weights, str) and init_weights.strip().lower() == "gaussian")
    )
    if not allowed_init:
        raise ValueError(
            f"unsupported LoRA init_lora_weights={init_weights!r} in {cfg_path}; "
            "only standard additive initializations (true, false, 'gaussian') are supported against unmodified base weights"
        )
    alpha = cfg.get("lora_alpha", r)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError(f"invalid lora_alpha={alpha!r} in {cfg_path}")
    use_rslora = bool(cfg.get("use_rslora", False))
    scaling = float(alpha) / (math.sqrt(float(r)) if use_rslora else float(r))
    return int(r), float(alpha), scaling, use_rslora


def shard_lora_pair(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    site: LoRASiteSpec,
    shard: TensorParallelShard,
    scaling: float,
    pad_rank: int,
    expected_rank: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard (A[r, full_in], B[full_out, r]) for TP, fold scaling, pad to pad_rank, transpose B."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(f"LoRA tensors for layer {site.layer} {site.module} must be 2D")
    r_a, in_dim = int(lora_a.shape[0]), int(lora_a.shape[1])
    out_dim, r_b = int(lora_b.shape[0]), int(lora_b.shape[1])
    if r_a != r_b or r_a <= 0 or r_a > pad_rank or (expected_rank is not None and r_a != expected_rank):
        raise ValueError(
            f"LoRA rank mismatch for layer {site.layer} {site.module}: "
            f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}, expected_rank={expected_rank}, pad_rank={pad_rank}"
        )
    if not torch.isfinite(lora_a).all() or not torch.isfinite(lora_b).all():
        raise ValueError(f"LoRA weights contain NaN/Inf for layer {site.layer} {site.module}")
    if in_dim != site.full_in_features or out_dim != site.full_out_features:
        raise ValueError(
            f"LoRA shape mismatch for layer {site.layer} {site.module}: "
            f"got A={tuple(lora_a.shape)} B={tuple(lora_b.shape)}, "
            f"expected in={site.full_in_features} out={site.full_out_features}"
        )

    if site.parallelism == "column":
        lo, hi = site.feature_range(shard, site.full_out_features)
        if hi - lo != site.out_features or site.in_features != site.full_in_features:
            raise ValueError(
                f"column-parallel LoRA shard mismatch for layer {site.layer} {site.module}: "
                f"partition=({lo},{hi}), site=({site.in_features},{site.out_features})"
            )
        a_local = lora_a
        b_local = lora_b[lo:hi, :]
    elif site.parallelism == "row":
        lo, hi = site.feature_range(shard, site.full_in_features)
        if hi - lo != site.in_features or site.out_features != site.full_out_features:
            raise ValueError(
                f"row-parallel LoRA shard mismatch for layer {site.layer} {site.module}: "
                f"partition=({lo},{hi}), site=({site.in_features},{site.out_features})"
            )
        a_local = lora_a[:, lo:hi]
        b_local = lora_b
    elif site.parallelism == "replicated":
        if site.in_features != site.full_in_features or site.out_features != site.full_out_features:
            raise ValueError(
                f"replicated LoRA shard mismatch for layer {site.layer} {site.module}: "
                f"site=({site.in_features},{site.out_features}), full=({site.full_in_features},{site.full_out_features})"
            )
        a_local = lora_a
        b_local = lora_b
    else:
        raise ValueError(f"unknown LoRA parallelism mode: {site.parallelism!r}")

    a_packed = torch.zeros((pad_rank, site.in_features), dtype=torch.bfloat16)
    b_t_packed = torch.zeros((pad_rank, site.out_features), dtype=torch.bfloat16)

    if not math.isfinite(float(scaling)):
        raise ValueError(f"non-finite LoRA scaling {scaling!r} for layer {site.layer} {site.module}")
    # Checkpoint slices can be short or empty on a padded rank. Leave the remaining features zero.
    a_packed[:r_a, :a_local.shape[1]].copy_(a_local.to(dtype=torch.bfloat16))
    # Store unscaled B^T in BF16; per-adapter alpha/r (or rsLoRA alpha/sqrt(r)) is applied in FP32
    # during shrink so irrational or fractional scalings do not suffer BF16 pre-rounding.
    b_t_packed[:r_a, :b_local.shape[0]].copy_(b_local.transpose(0, 1).contiguous().to(dtype=torch.bfloat16))
    if (
        not torch.isfinite(a_packed).all()
        or not torch.isfinite(b_t_packed).all()
        or not torch.isfinite(b_local.to(dtype=torch.float32) * float(scaling)).all()
    ):
        raise ValueError(
            f"scaled/BF16 LoRA weights overflowed to non-finite values for layer {site.layer} {site.module}"
        )
    return a_packed.contiguous(), b_t_packed.contiguous()


def load_lora_bank(
    adapter_paths: Sequence[str | Path],
    site_specs: Sequence[LoRASiteSpec],
    *,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    rank_alignment: int = 16,
) -> LoadedLoRABank:
    """Load and validate 1..N PEFT LoRA directories against a model's declared injection sites."""
    if not adapter_paths:
        raise ValueError("load_lora_bank requires at least one adapter directory")
    if len(adapter_paths) > 256:
        raise ValueError(f"at most 256 LoRA adapters supported, got {len(adapter_paths)}")

    allowed: dict[tuple[int, str], LoRASiteSpec] = {spec.key: spec for spec in site_specs}
    if len(allowed) != len(site_specs):
        raise ValueError("duplicate LoRASiteSpec entries in model site table")
    for spec in site_specs:
        expected_par = PROJECTION_PARALLELISM.get(spec.module)
        if expected_par is not None and spec.parallelism != expected_par:
            raise ValueError(
                f"LoRA site {spec.module!r} parallelism mismatch: expected {expected_par!r}, got {spec.parallelism!r}"
            )

    parsed_meta: list[tuple[Path, int, float, float, str, dict[tuple[int, str], dict[str, str]], dict[str, torch.Tensor]]] = []
    max_rank = 0
    active_keys: set[tuple[int, str]] = set()

    for raw_path in adapter_paths:
        adapter_dir = Path(raw_path).resolve()
        cfg_path = adapter_dir / "adapter_config.json"
        if not cfg_path.is_file():
            raise ValueError(f"LoRA adapter missing adapter_config.json: {adapter_dir}")
        weights_path = adapter_dir / "adapter_model.safetensors"
        if not weights_path.is_file():
            raise ValueError(f"LoRA adapter missing adapter_model.safetensors: {adapter_dir}")

        # Read both files once into immutable bytes so hashing and parsing/tensor loading
        # operate on the exact same snapshot with zero TOCTOU window.
        cfg_bytes = cfg_path.read_bytes()
        wt_bytes = weights_path.read_bytes()
        r, alpha, scaling, _ = _parse_adapter_config(cfg_bytes, cfg_path)
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
        wt_sha = hashlib.sha256(wt_bytes).hexdigest()
        adapter_sha = member_digest(cfg_sha, wt_sha)
        raw_tensors = load_safetensors(wt_bytes)

        key_map: dict[tuple[int, str], dict[str, str]] = {}
        for tensor_name in raw_tensors:
            match = _LAYER_KEY_RE.match(tensor_name)
            if match is None:
                raise ValueError(
                    f"unsupported or unrecognized LoRA tensor key {tensor_name!r} in {weights_path}"
                )
            layer = int(match.group(1))
            module = match.group(2)
            side = match.group(3)
            site_key = (layer, module)
            if site_key not in allowed:
                raise ValueError(
                    f"LoRA tensor {tensor_name!r} targets layer {layer} {module}, "
                    "which is not a supported injection site for this model"
                )
            entry = key_map.setdefault(site_key, {})
            if side in entry:
                raise ValueError(f"duplicate {side} tensor for {site_key} in {weights_path}")
            entry[side] = tensor_name
            active_keys.add(site_key)

        if not key_map:
            raise ValueError(f"LoRA adapter {adapter_dir} contains no supported LoRA weights")
        for site_key, pair in key_map.items():
            if "lora_A" not in pair or "lora_B" not in pair:
                raise ValueError(f"LoRA adapter {adapter_dir} missing lora_A or lora_B for {site_key}")

        max_rank = max(max_rank, r)
        parsed_meta.append((adapter_dir, r, alpha, scaling, adapter_sha, key_map, raw_tensors))

    ordered_sites = tuple(spec for spec in site_specs if spec.key in active_keys)
    pad_rank = align_rank(max_rank, alignment=rank_alignment)
    if pad_rank > MAX_PAD_RANK:
        raise ValueError(f"padded LoRA rank {pad_rank} exceeds MAX_PAD_RANK={MAX_PAD_RANK}")

    adapters: list[LoadedLoRAAdapter] = []
    bank_hasher = hashlib.sha256()
    # Keep bank_sha256 rank-invariant across TP ranks so server_config["identity"] agrees
    # across every rank in a multi-GPU deployment (per-rank extent caches include -tpW-rR).
    bank_hasher.update(f"world={shard.world_size}:pad_rank={pad_rank}:".encode("ascii"))
    for s in ordered_sites:
        bank_hasher.update(
            f"site={s.layer}:{s.module}:{s.full_in_features}:{s.full_out_features}:{s.parallelism};".encode("ascii")
        )
    for idx, (adapter_dir, r, alpha, scaling, adapter_sha, key_map, raw_tensors) in enumerate(parsed_meta, start=1):
        sharded_weights: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for site in ordered_sites:
            pair = key_map.get(site.key)
            if pair is None:
                a_z = torch.zeros((pad_rank, site.in_features), dtype=torch.bfloat16)
                b_z = torch.zeros((pad_rank, site.out_features), dtype=torch.bfloat16)
                sharded_weights[site.key] = (a_z, b_z)
            else:
                lora_a = raw_tensors[pair["lora_A"]]
                lora_b = raw_tensors[pair["lora_B"]]
                sharded_weights[site.key] = shard_lora_pair(
                    lora_a,
                    lora_b,
                    site=site,
                    shard=shard,
                    scaling=scaling,
                    pad_rank=pad_rank,
                    expected_rank=r,
                )
        bank_hasher.update(f"{idx}:{adapter_sha}:".encode("ascii"))
        adapters.append(
            LoadedLoRAAdapter(
                adapter_id=idx,
                name=adapter_dir.name,
                path=adapter_dir,
                rank=r,
                lora_alpha=alpha,
                scaling=scaling,
                sha256=adapter_sha,
                weights=sharded_weights,
            )
        )

    bank_hasher.update(f"pad_rank={pad_rank}:sites={len(ordered_sites)}".encode("ascii"))
    return LoadedLoRABank(
        adapters=tuple(adapters),
        sites=ordered_sites,
        max_rank=max_rank,
        pad_rank=pad_rank,
        bank_sha256=bank_hasher.hexdigest(),
    )
