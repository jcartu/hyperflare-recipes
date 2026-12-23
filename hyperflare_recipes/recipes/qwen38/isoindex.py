# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8 / Qwen4 recipe bridge for IsoIndex isotropic bit-plane sparse attention.

Full credit for the IsoIndex formulation, Centered Bures gauge, nested bit-plane
codecs (2+2b / 2+4b), and pure-CuTeDSL SM120 kernels belongs to Antonio Fiumano
(``repne`` / ``repne_00603_12051``, https://github.com/repne/isoindex, Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from b12x.attention import isoindex as b12x_isoindex
from b12x.attention.isoindex.presets import IsoIndexConfig

_DEFAULT_MAX_BATCH_GROUPS = 8 * 1024 * 1024  # ~128 MiB workspace ceiling (matches b12x QSA)
_QWEN_HEAD_DIM = 256
_QWEN_SOFTMAX_SCALE = 1.0 / (_QWEN_HEAD_DIM ** 0.5)


@dataclass(frozen=True)
class IsoIndexRuntime:
    """Device-shared IsoIndex workspace and per-layer Centered Bures gauges for all QSA layers."""

    config: IsoIndexConfig
    workspace: object
    gauge: object
    device: torch.device
    gauge_path: str | None = None
    _layer_gauges: dict[int, object] | None = None

    @classmethod
    def allocate(
        cls,
        *,
        config: IsoIndexConfig,
        max_batch: int,
        max_seq_len: int,
        device: torch.device,
        gauge_path: str | None = None,
    ) -> IsoIndexRuntime:
        max_groups = max(1, (int(max_seq_len) + config.group_size - 1) // config.group_size)
        ws_batch = max(1, min(int(max_batch), 64))
        max_batch_groups = max(max_groups, min(ws_batch * max_groups, _DEFAULT_MAX_BATCH_GROUPS))
        ws = b12x_isoindex.allocate_workspace(
            max_batch=ws_batch,
            max_groups=max_groups,
            config=config,
            device=device,
            max_batch_groups=max_batch_groups,
        )
        dev = torch.device(device)
        if gauge_path is not None and not Path(gauge_path).expanduser().is_file():
            raise FileNotFoundError(f"isoindex gauge file not found: {gauge_path}")
        default_gauge = b12x_isoindex.build_identity_gauge(dev)
        return cls(
            config=config,
            workspace=ws,
            gauge=default_gauge,
            device=dev,
            gauge_path=gauge_path,
            _layer_gauges={},
        )

    def gauge_for_layer(self, layer_idx: int):
        """Return the per-layer calibrated gauge when ``gauge_path`` is configured, else identity."""
        if self.gauge_path is None:
            return self.gauge
        idx = int(layer_idx)
        cache = self._layer_gauges if self._layer_gauges is not None else {}
        if idx not in cache:
            cache[idx] = b12x_isoindex.load_calibrated_gauge(self.gauge_path, idx, self.device)
        return cache[idx]


def _resolve_layer_idx(attention) -> int:
    module = getattr(attention, "module", None)
    idx = getattr(module, "layer_idx", None)
    if isinstance(idx, int):
        return idx
    name = str(getattr(attention, "name", ""))
    parts = name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part in ("layer", "layers") and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 0


class FunctionalIsoIndexQSA:
    """Drop-in functional replacement for ``FunctionalQSA`` backed by ``b12x.attention.isoindex``.

    Routes dynamic QSA state reads/writes through ``PreparedIsoIndexRunner``
    (``b12x::isoindex_select_and_attend``) so ``torch.export``, ``torch.compile``,
    and Helios CUDA graph capture preserve exact in-place mutations on the Helios
    paged ``isoindex_msb``, ``isoindex_scale``, ``isoindex_lsb``, and ``raw_k_ring``
    buffers.
    """

    def __init__(self, attention, runtime: IsoIndexRuntime, *, max_batch: int) -> None:
        self.runtime = runtime
        self.layer_idx = _resolve_layer_idx(attention)
        self.tokens = int(attention.tokens)
        self.q_heads = int(attention.q_heads)
        self.kv_heads = int(attention.kv_heads)
        self.cache_only = bool(attention.cache_only)
        self.selection_only = attention.sparse is not None
        self.use_prefill_quad = self.tokens > int(max_batch)
        self.attention_splits = 8

        from b12x.attention.qsa._sparse_gqa_cute_config import split_row_limit

        self._use_direct = self.tokens > split_row_limit(self.kv_heads)
        self.runner = b12x_isoindex.PreparedIsoIndexRunner(
            config=runtime.config,
            ws=runtime.workspace,
            gauge=runtime.gauge_for_layer(self.layer_idx),
            softmax_scale=_QWEN_SOFTMAX_SCALE,
            apply_norm_rope=False,
            rms_eps=float(attention.module.config.rms_norm_eps),
            attention_splits=1 if self._use_direct else self.attention_splits,
            direct=self._use_direct,
            use_prefill_quad=self.use_prefill_quad,
            selection_only=self.selection_only,
            cache_only=self.cache_only,
            position_axes=3,
            mrope_sections=(11, 11, 10),
            mrope_interleaved=True,
            selected_forward_fp8=False,
        )

    def _allocate_partials(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cache_only or self.selection_only or self._use_direct:
            empty = torch.empty((0,), dtype=torch.float32, device=device)
            return empty, empty
        partial_output = torch.empty(
            (self.tokens, self.attention_splits, self.q_heads, _QWEN_HEAD_DIM),
            dtype=torch.float32,
            device=device,
        )
        partial_lse = torch.empty(
            (self.tokens, self.attention_splits, self.q_heads),
            dtype=torch.float32,
            device=device,
        )
        return partial_output, partial_lse

    def warmup(self, bindings: dict[str, torch.Tensor], dynamic: dict[str, torch.Tensor]) -> None:
        """Prime and compile all CuTeDSL and Triton kernels prior to CUDA graph capture."""
        dev = dynamic["query"].device
        if dev.type != "cuda":
            return
        partial_output, partial_lse = self._allocate_partials(dev)
        self._invoke(bindings, dynamic, partial_output, partial_lse)

    def _invoke(
        self,
        bindings: dict[str, torch.Tensor],
        dynamic: dict[str, torch.Tensor],
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
    ) -> None:
        self.runner(
            query=dynamic["query"],
            index_query=dynamic["index_query"],
            raw_index_key=dynamic["raw_index_key"],
            main_k_cache=bindings["main_k_cache"],
            main_v_cache=bindings["main_v_cache"],
            k_descale=bindings["k_descale"],
            v_descale=bindings["v_descale"],
            main_block_table=bindings["main_block_table"],
            comp_block_table=bindings["compressed_block_table"],
            raw_state_slot_ids=bindings["raw_state_slot_ids"],
            request_ids=dynamic["request_ids"],
            query_positions=dynamic["query_positions"],
            sequence_lengths=dynamic["sequence_lengths"],
            q_norm_w=bindings["index_q_norm_weight"],
            k_norm_w=bindings["index_k_norm_weight"],
            rope_cos=bindings["rope_cos"],
            rope_sin=bindings["rope_sin"],
            isoindex_msb=bindings["isoindex_msb"],
            isoindex_scale=bindings["isoindex_scale"],
            isoindex_lsb=bindings["isoindex_lsb"],
            raw_k_ring=bindings["raw_k_ring"],
            raw_logical_positions=bindings["raw_logical_positions"],
            raw_rope_positions=bindings["raw_rope_positions"],
            output=bindings["output"],
            selected_positions=bindings["selected_positions"],
            partial_output=partial_output,
            partial_lse=partial_lse,
            rope_positions=dynamic["rope_positions"],
            query_start_loc=dynamic["query_start_loc"],
            is_prefilling=dynamic["is_prefilling"],
            raw_interval_start_positions=bindings["raw_interval_start_positions"],
        )

    def __call__(
        self,
        source: torch.Tensor,
        bindings: dict[str, torch.Tensor],
        dynamic: dict[str, torch.Tensor],
        workspace: torch.Tensor,
    ) -> None:
        del source, workspace
        partial_output, partial_lse = self._allocate_partials(dynamic["query"].device)
        self._invoke(bindings, dynamic, partial_output, partial_lse)


__all__ = [
    "FunctionalIsoIndexQSA",
    "IsoIndexRuntime",
]
