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
from typing import Any

from safetensors.torch import load as load_safetensors
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard

MAX_PAD_RANK = 2048

DRAFT_FC_LAYER = -1

PROJECTION_PARALLELISM: Mapping[str, str] = {
    "self_attn.q_proj": "column",
    "self_attn.k_proj": "column",
    "self_attn.v_proj": "column",
    "self_attn.o_proj": "row",
    "linear_attn.in_proj_qkv": "column",
    "linear_attn.in_proj_z": "column",
    "linear_attn.out_proj": "row",
    "mlp.gate_proj": "column",
    "mlp.up_proj": "column",
    "mlp.down_proj": "row",
    "mlp.shared_expert.gate_proj": "column",
    "mlp.shared_expert.up_proj": "column",
    "mlp.shared_expert.down_proj": "row",
    "draft.fc": "column",
    "draft.self_attn.q_proj": "column",
    "draft.self_attn.k_proj": "column",
    "draft.self_attn.v_proj": "column",
    "draft.self_attn.o_proj": "row",
    "draft.mlp.gate_proj": "column",
    "draft.mlp.up_proj": "column",
    "draft.mlp.down_proj": "row",
}

_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
    r"layers\.([0-9]+)\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.(?:shared_expert\.)?(?:gate_proj|up_proj|down_proj))\."
    r"(lora_A|lora_B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)

_DRAFT_FC_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:draft\.)?fc\."
    r"(lora_A|lora_B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)

_DRAFT_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?draft\.layers\.([0-9]+)\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))\."
    r"(lora_A|lora_B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)

_SIBLING_DRAFT_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:draft\.)?layers\.([0-9]+)\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))\."
    r"(lora_A|lora_B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)


def _parse_lora_tensor_key(tensor_name: str, *, is_draft_file: bool = False) -> tuple[int, str, str] | None:
    if is_draft_file:
        m_fc = _DRAFT_FC_KEY_RE.match(tensor_name)
        if m_fc is not None:
            return (DRAFT_FC_LAYER, "draft.fc", m_fc.group(1))
        m_dl = _SIBLING_DRAFT_LAYER_KEY_RE.match(tensor_name)
        if m_dl is not None:
            return (int(m_dl.group(1)), f"draft.{m_dl.group(2)}", m_dl.group(3))
        return None
    m_layer = _LAYER_KEY_RE.match(tensor_name)
    if m_layer is not None:
        return (int(m_layer.group(1)), m_layer.group(2), m_layer.group(3))
    m_df = _DRAFT_FC_KEY_RE.match(tensor_name)
    if m_df is not None and "draft.fc." in tensor_name:
        return (DRAFT_FC_LAYER, "draft.fc", m_df.group(1))
    m_dl = _DRAFT_LAYER_KEY_RE.match(tensor_name)
    if m_dl is not None:
        return (int(m_dl.group(1)), f"draft.{m_dl.group(2)}", m_dl.group(3))
    return None


def build_dflash2_lora_sites(draft_config: Any, shard: TensorParallelShard) -> tuple[LoRASiteSpec, ...]:
    """Build TP-sharded LoRASiteSpec entries for DFlash2 context projection and draft layers."""
    c, a = draft_config.text, draft_config.attention
    hidden = int(c["hidden_size"])
    intermediate = int(c["intermediate_size"])
    fc_in = int(draft_config.fc_in_features) if hasattr(draft_config, "fc_in_features") else hidden * len(c["dflash_config"]["target_layer_ids"])
    fc_lo, fc_hi = shard.partition(hidden, alignment=64)
    q_full = int(a.heads * a.key_dim)
    kv_full = int(a.kv_heads * a.key_dim)
    q_lo, q_hi = shard.partition(q_full, alignment=a.key_dim)
    kv_first, kv_last = shard.replicated_partition(a.kv_heads)
    kv_lo, kv_hi = kv_first * a.key_dim, kv_last * a.key_dim
    mlp_lo, mlp_hi = shard.partition(intermediate, alignment=128)

    sites: list[LoRASiteSpec] = [
        LoRASiteSpec(
            layer=DRAFT_FC_LAYER,
            module="draft.fc",
            in_features=fc_in,
            out_features=fc_hi - fc_lo,
            full_in_features=fc_in,
            full_out_features=hidden,
            parallelism="column",
            shard_range=(fc_lo, fc_hi),
        )
    ]
    for i in range(int(draft_config.layers)):
        sites.extend(
            (
                LoRASiteSpec(
                    layer=i,
                    module="draft.self_attn.q_proj",
                    in_features=hidden,
                    out_features=q_hi - q_lo,
                    full_in_features=hidden,
                    full_out_features=q_full,
                    parallelism="column",
                    shard_range=(q_lo, q_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.self_attn.k_proj",
                    in_features=hidden,
                    out_features=kv_hi - kv_lo,
                    full_in_features=hidden,
                    full_out_features=kv_full,
                    parallelism="column",
                    shard_range=(kv_lo, kv_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.self_attn.v_proj",
                    in_features=hidden,
                    out_features=kv_hi - kv_lo,
                    full_in_features=hidden,
                    full_out_features=kv_full,
                    parallelism="column",
                    shard_range=(kv_lo, kv_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.self_attn.o_proj",
                    in_features=q_hi - q_lo,
                    out_features=hidden,
                    full_in_features=q_full,
                    full_out_features=hidden,
                    parallelism="row",
                    shard_range=(q_lo, q_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.mlp.gate_proj",
                    in_features=hidden,
                    out_features=mlp_hi - mlp_lo,
                    full_in_features=hidden,
                    full_out_features=intermediate,
                    parallelism="column",
                    shard_range=(mlp_lo, mlp_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.mlp.up_proj",
                    in_features=hidden,
                    out_features=mlp_hi - mlp_lo,
                    full_in_features=hidden,
                    full_out_features=intermediate,
                    parallelism="column",
                    shard_range=(mlp_lo, mlp_hi),
                ),
                LoRASiteSpec(
                    layer=i,
                    module="draft.mlp.down_proj",
                    in_features=mlp_hi - mlp_lo,
                    out_features=hidden,
                    full_in_features=intermediate,
                    full_out_features=hidden,
                    parallelism="row",
                    shard_range=(mlp_lo, mlp_hi),
                ),
            )
        )
    return tuple(sites)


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

    @property
    def has_draft_sites(self) -> bool:
        return any(site.module.startswith("draft.") for site in self.sites)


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
        lo, hi = (
            site.shard_range
            if site.shard_range is not None
            else shard.partition(site.full_out_features)
        )
        if (
            lo < 0
            or hi > site.full_out_features
            or hi - lo != site.out_features
            or site.in_features != site.full_in_features
        ):
            raise ValueError(
                f"column-parallel LoRA shard mismatch for layer {site.layer} {site.module}: "
                f"partition=({lo},{hi}), site=({site.in_features},{site.out_features})"
            )
        a_local = lora_a
        b_local = lora_b[lo:hi, :]
    elif site.parallelism == "row":
        lo, hi = (
            site.shard_range
            if site.shard_range is not None
            else shard.partition(site.full_in_features)
        )
        if (
            lo < 0
            or hi > site.full_in_features
            or hi - lo != site.in_features
            or site.out_features != site.full_out_features
        ):
            raise ValueError(
                f"row-parallel LoRA shard mismatch for layer {site.layer} {site.module}: "
                f"partition=({lo},{hi}), site=({site.in_features},{site.out_features})"
            )
        a_local = lora_a[:, lo:hi]
        b_local = lora_b
    else:
        raise ValueError(f"unknown LoRA parallelism mode: {site.parallelism!r}")

    a_packed = torch.zeros((pad_rank, site.in_features), dtype=torch.bfloat16)
    b_t_packed = torch.zeros((pad_rank, site.out_features), dtype=torch.bfloat16)

    a_packed[:r_a, :].copy_(a_local.to(dtype=torch.bfloat16))
    b_scaled_t = (b_local.to(dtype=torch.float32) * float(scaling)).transpose(0, 1).contiguous()
    b_t_packed[:r_a, :].copy_(b_scaled_t.to(dtype=torch.bfloat16))
    if not torch.isfinite(a_packed).all() or not torch.isfinite(b_t_packed).all():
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

    parsed_meta: list[
        tuple[
            Path,
            int,
            float,
            float,
            str,
            dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float, int]],
        ]
    ] = []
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

        # Read files once into immutable bytes so hashing and tensor loading operate
        # on the exact same snapshot with zero TOCTOU window.
        cfg_bytes = cfg_path.read_bytes()
        wt_bytes = weights_path.read_bytes()
        r, alpha, scaling, _ = _parse_adapter_config(cfg_bytes, cfg_path)
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
        wt_sha = hashlib.sha256(wt_bytes).hexdigest()
        sha_parts = [f"{cfg_sha}:{wt_sha}"]
        raw_tensors = load_safetensors(wt_bytes)

        site_pairs: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float, int]] = {}
        key_map: dict[tuple[int, str], dict[str, str]] = {}
        for tensor_name in raw_tensors:
            parsed = _parse_lora_tensor_key(tensor_name, is_draft_file=False)
            if parsed is None:
                raise ValueError(
                    f"unsupported or unrecognized LoRA tensor key {tensor_name!r} in {weights_path}"
                )
            layer, module, side = parsed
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

        for site_key, pair in key_map.items():
            if "lora_A" not in pair or "lora_B" not in pair:
                raise ValueError(f"LoRA adapter {adapter_dir} missing lora_A or lora_B for {site_key}")
            site_pairs[site_key] = (raw_tensors[pair["lora_A"]], raw_tensors[pair["lora_B"]], scaling, r)

        # Optional sibling draft LoRA pack (LoRA-synced DFlash2 / MTP draft weights in the same slab).
        draft_cfg_path = adapter_dir / "draft_adapter_config.json"
        draft_wt_path = adapter_dir / "draft_adapter_model.safetensors"
        if draft_cfg_path.is_file() != draft_wt_path.is_file():
            raise ValueError(
                f"LoRA adapter {adapter_dir} must provide both draft_adapter_config.json "
                "and draft_adapter_model.safetensors together (or neither)"
            )
        if draft_wt_path.is_file():
            d_cfg_bytes = draft_cfg_path.read_bytes()
            d_wt_bytes = draft_wt_path.read_bytes()
            d_r, _, d_scaling, _ = _parse_adapter_config(d_cfg_bytes, draft_cfg_path)
            sha_parts.append(
                f"draft:{hashlib.sha256(d_cfg_bytes).hexdigest()}:{hashlib.sha256(d_wt_bytes).hexdigest()}"
            )
            d_raw = load_safetensors(d_wt_bytes)
            d_map: dict[tuple[int, str], dict[str, str]] = {}
            for tensor_name in d_raw:
                parsed = _parse_lora_tensor_key(tensor_name, is_draft_file=True)
                if parsed is None:
                    raise ValueError(
                        f"unsupported or unrecognized draft LoRA tensor key {tensor_name!r} in {draft_wt_path}"
                    )
                layer, module, side = parsed
                site_key = (layer, module)
                if site_key not in allowed:
                    raise ValueError(
                        f"draft LoRA tensor {tensor_name!r} targets {site_key}, "
                        "which is not a supported draft injection site for this model"
                    )
                if site_key in site_pairs:
                    raise ValueError(
                        f"duplicate draft LoRA site {site_key} defined in both adapter_model.safetensors "
                        f"and draft_adapter_model.safetensors in {adapter_dir}"
                    )
                entry = d_map.setdefault(site_key, {})
                if side in entry:
                    raise ValueError(f"duplicate {side} tensor for {site_key} in {draft_wt_path}")
                entry[side] = tensor_name
                active_keys.add(site_key)
            for site_key, pair in d_map.items():
                if "lora_A" not in pair or "lora_B" not in pair:
                    raise ValueError(f"draft LoRA adapter {adapter_dir} missing lora_A or lora_B for {site_key}")
                site_pairs[site_key] = (d_raw[pair["lora_A"]], d_raw[pair["lora_B"]], d_scaling, d_r)
            max_rank = max(max_rank, d_r)

        if not site_pairs:
            raise ValueError(f"LoRA adapter {adapter_dir} contains no supported LoRA weights")

        adapter_sha = hashlib.sha256("|".join(sha_parts).encode("ascii")).hexdigest()
        max_rank = max(max_rank, r)
        parsed_meta.append((adapter_dir, r, alpha, scaling, adapter_sha, site_pairs))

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
    for idx, (adapter_dir, r, alpha, scaling, adapter_sha, site_pairs) in enumerate(parsed_meta, start=1):
        sharded_weights: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for site in ordered_sites:
            entry = site_pairs.get(site.key)
            if entry is None:
                a_z = torch.zeros((pad_rank, site.in_features), dtype=torch.bfloat16)
                b_z = torch.zeros((pad_rank, site.out_features), dtype=torch.bfloat16)
                sharded_weights[site.key] = (a_z, b_z)
            else:
                lora_a, lora_b, site_scaling, site_rank = entry
                sharded_weights[site.key] = shard_lora_pair(
                    lora_a,
                    lora_b,
                    site=site,
                    shard=shard,
                    scaling=site_scaling,
                    pad_rank=pad_rank,
                    expected_rank=site_rank,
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
