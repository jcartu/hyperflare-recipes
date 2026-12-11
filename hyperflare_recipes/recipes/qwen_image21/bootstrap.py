# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation and CUDA-graph capture for Qwen/Qwen-Image-2.1-Turbo on Flare v0.7.4."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from ignition.components.capacity import request_capacity
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import frontend_assets, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.tuning import PreparationSession
from ignition.progress import phase
import torch

from hyperflare_recipes.components.diffusion_completion import (
    COMPLETION_RECORD_FIELDS,
    DiffusionCompletionWriter,
)
from hyperflare_recipes.components.philox_noise import philox_randn

from .text_encoder import (
    SYSTEM_PROMPT_DROP_TOKENS,
    Qwen3VLTextEncoder,
    load_qwen3_vl_text_encoder,
)
from .transformer import (
    QwenImage21Transformer,
    load_qwen_image21_transformer,
    unpack_latents,
)
from .vae import QwenImage21VaeDecoder, load_qwen_image21_vae_decoder

MAX_PROMPT_TOKENS = 512
MAX_PREFIX_TOKENS = 512  # padded to multiple of 128 for fast SM120 FMHA additive masks
NUM_DIT_LAYERS = 32
NUM_DIT_HEADS = 32
DIT_HEAD_DIM = 128
LATENT_CHANNELS = 64
VAE_SCALE_FACTOR = 16
MAX_PATCH_TOKENS = 16384  # covers 1024x1024 (4096), 1536x1024/1024x1536 (6144), 2048x2048 (16384)

# Per-request STATE_ROWS byte layout (all offsets 256-byte aligned).
LATENT_OFFSET = 0
LATENT_BYTES = MAX_PATCH_TOKENS * LATENT_CHANNELS * 4  # 4,194,304 bytes (FP32)
KV_CACHE_OFFSET = LATENT_OFFSET + LATENT_BYTES
# Prefix K and V caches: each [NUM_DIT_LAYERS, MAX_PREFIX_TOKENS, NUM_DIT_HEADS, DIT_HEAD_DIM] BF16
KV_HALF_BYTES = NUM_DIT_LAYERS * MAX_PREFIX_TOKENS * NUM_DIT_HEADS * DIT_HEAD_DIM * 2  # 134,217,728 B (128 MiB)
KV_CACHE_BYTES = 2 * KV_HALF_BYTES  # 268,435,456 B (256 MiB)
CAP_LEN_OFFSET = KV_CACHE_OFFSET + KV_CACHE_BYTES
CAP_LEN_BYTES = 256  # int32 at offset 0
STATE_ROW_BYTES = CAP_LEN_OFFSET + CAP_LEN_BYTES  # 272,630,016 B (~260 MiB)

# (width, height, default_variant) - all multiples of 32 (2 * VAE_SCALE_FACTOR)
DEFAULT_RESOLUTIONS: tuple[tuple[int, int, bool], ...] = (
    (1024, 1024, True),
    (1536, 1024, False),
    (1024, 1536, False),
)

# Qwen-Image-2.1-Turbo uses the 8-step distilled FlowMatch schedule from Qwen/Qwen-Image-2.1-Turbo@fc13ba19.
DEFAULT_STEPS = 8
MIN_STEPS = DEFAULT_STEPS
MAX_STEPS = DEFAULT_STEPS

_ENCODE_INPUTS = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
)
_DENOISE_INPUTS = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_index",
    "diffusion_step_count",
)
_DECODE_INPUTS = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "image_width",
    "image_height",
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Qwen-Image-2.1-Turbo."""

    device: int = 0
    resolutions: tuple[tuple[int, int, bool], ...] = DEFAULT_RESOLUTIONS
    transformer_dtype: torch.dtype = torch.bfloat16
    text_encoder_dtype: torch.dtype = torch.bfloat16
    vae_dtype: torch.dtype = torch.bfloat16


def patch_tokens_for_resolution(width: int, height: int) -> int:
    multiple = VAE_SCALE_FACTOR * 2  # 32 px
    if width <= 0 or height <= 0 or width % multiple != 0 or height % multiple != 0:
        raise ValueError(f"resolution {width}x{height} must be positive multiples of {multiple}")
    tokens = (height // VAE_SCALE_FACTOR) * (width // VAE_SCALE_FACTOR)
    if tokens > MAX_PATCH_TOKENS or tokens % 4 != 0:
        raise ValueError(
            f"resolution {width}x{height} yields {tokens} latent tokens; expected multiple of 4 <= {MAX_PATCH_TOKENS}"
        )
    return tokens


def build_signatures_and_contract(
    *,
    resolutions: tuple[tuple[int, int, bool], ...] = DEFAULT_RESOLUTIONS,
    input_vocabulary: int = 151936,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    state_row_bytes: int = STATE_ROW_BYTES,
) -> tuple[dict[str, GraphSignature], dict]:
    """Construct GraphSignatures and validated v3 ModelContract for Qwen-Image-2.1-Turbo."""
    signatures: dict[str, GraphSignature] = {
        f"encode_b1_{max_prompt_tokens}": GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=max_prompt_tokens,
            inputs=_ENCODE_INPUTS,
        ),
    }
    outputs: dict[str, list[dict]] = {}
    seen_patch_counts: list[int] = []
    for width, height, _ in resolutions:
        pt = patch_tokens_for_resolution(width, height)
        if pt not in seen_patch_counts:
            seen_patch_counts.append(pt)
            signatures[f"denoise_b1_{pt}"] = GraphSignature(
                kind="diffusion_denoise",
                batch_capacity=1,
                token_capacity=pt,
                inputs=_DENOISE_INPUTS,
            )
    for width, height, is_default in resolutions:
        pt = patch_tokens_for_resolution(width, height)
        buf_name = f"rgba_{width}x{height}"
        graph_name = f"decode_b1_{width}x{height}"
        signatures[graph_name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=pt,
            inputs=_DECODE_INPUTS,
            output_bindings=(OutputReadback(buf_name, rank_zero_only=True),),
        )
        # Native 4-channel RGBA output: Flare v0.7.4 encodes RGBA PNG, RGBA WebP, and RGBX JPEG.
        outputs[graph_name] = [c.output_binding(buf_name, pb.IMAGE_RGBA_U8, default_variant=is_default)]

    continuation = c.state_view("state_pool", state_row_bytes)
    graphs = c.graph_contracts(
        signatures,
        {
            "diffusion_encode": c.diffusion_inputs("diffusion_encode"),
            "diffusion_denoise": c.diffusion_inputs("diffusion_denoise"),
            "diffusion_decode": c.diffusion_inputs("diffusion_decode"),
        },
        continuation=continuation,
        pending=None,
        outputs=outputs,
    )
    model_contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        page_tokens=0,
        page_tables=[],
        regions=[],
        graphs=graphs,
        frontend=c.diffusion_frontend(),
        iteration_bounds=c.iteration_bounds(
            default_steps=DEFAULT_STEPS,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )
    return signatures, model_contract


def _recipe_identity(snapshot: Path, config: PreparationConfig) -> str:
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    template_path = Path(__file__).parent / "assets" / "chat_template.jinja"
    sources["assets/chat_template.jinja"] = hashlib.sha256(template_path.read_bytes()).hexdigest()
    components_dir = Path(__file__).parents[2] / "components"
    for name in ("diffusion_completion.py", "philox_noise.py"):
        sources[f"components/{name}"] = hashlib.sha256((components_dir / name).read_bytes()).hexdigest()
    payload = {
        "recipe": "qwen_image21",
        "sources": sources,
        "resolutions": [[w, h, d] for w, h, d in config.resolutions],
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "max_active": config.max_active,
        "transformer_dtype": str(config.transformer_dtype),
        "text_encoder_dtype": str(config.text_encoder_dtype),
        "vae_dtype": str(config.vae_dtype),
        "compile_decoder": bool(config.compile_decoder),
        "model_index": json.loads((snapshot / "model_index.json").read_text(encoding="utf-8")),
        "text_encoder_config": json.loads((snapshot / "text_encoder" / "config.json").read_text(encoding="utf-8")),
        "transformer_config": json.loads((snapshot / "transformer" / "config.json").read_text(encoding="utf-8")),
        "vae_config": json.loads((snapshot / "vae" / "config.json").read_text(encoding="utf-8")),
        "scheduler_config": json.loads((snapshot / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8")),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class _StateViews:
    """Typed views over flat uint8 state_pool [state_rows, STATE_ROW_BYTES]."""

    def __init__(self, state_pool: torch.Tensor) -> None:
        rows = int(state_pool.shape[0])
        self.pool = state_pool
        self.latents = (
            state_pool[:, LATENT_OFFSET : LATENT_OFFSET + LATENT_BYTES]
            .view(torch.float32)
            .view(rows, MAX_PATCH_TOKENS, LATENT_CHANNELS)
        )
        self.k_cache = (
            state_pool[:, KV_CACHE_OFFSET : KV_CACHE_OFFSET + KV_HALF_BYTES]
            .view(torch.bfloat16)
            .view(rows, NUM_DIT_LAYERS, MAX_PREFIX_TOKENS, NUM_DIT_HEADS, DIT_HEAD_DIM)
        )
        self.v_cache = (
            state_pool[:, KV_CACHE_OFFSET + KV_HALF_BYTES : KV_CACHE_OFFSET + KV_CACHE_BYTES]
            .view(torch.bfloat16)
            .view(rows, NUM_DIT_LAYERS, MAX_PREFIX_TOKENS, NUM_DIT_HEADS, DIT_HEAD_DIM)
        )
        self.cap_len = (
            state_pool[:, CAP_LEN_OFFSET : CAP_LEN_OFFSET + 4]
            .view(torch.int32)
            .view(rows)
        )


def _build_forwards(
    *,
    text_encoder: Qwen3VLTextEncoder,
    transformer: QwenImage21Transformer,
    vae: QwenImage21VaeDecoder,
    buffers: dict[str, torch.Tensor],
    state_views: _StateViews,
    completion_writer: DiffusionCompletionWriter,
    resolutions: tuple[tuple[int, int, bool], ...],
) -> dict[str, object]:
    """Create zero-argument captured callables for encode, denoise, and decode graphs."""
    req_state_rows = buffers["request_state_rows"]
    row_slot_ids = buffers["row_slot_ids"]
    row_generations = buffers["row_generations"]
    live_rows = buffers["live_rows"]
    sampling_seed = buffers["sampling_seed"]
    image_width = buffers["image_width"]
    image_height = buffers["image_height"]
    token_ids = buffers["token_ids"]
    query_lengths = buffers["query_lengths"]
    step_index = buffers["diffusion_step_index"]
    step_count = buffers["diffusion_step_count"]
    pool_rows = int(state_views.pool.shape[0])
    slots = int(req_state_rows.shape[0])
    memory_capacity = buffers.get("memory_capacity")

    def _active_state_idx() -> tuple[torch.Tensor, torch.Tensor]:
        # request_state_rows is REQUEST_ROW-indexed (physical slot); resolve via clamped row_slot_ids[0].
        slot = row_slot_ids[0:1].to(torch.long)
        slot_ok = (slot >= 0) & (slot < slots)
        safe_slot = slot.clamp(0, slots - 1)
        raw = req_state_rows[safe_slot, 0].to(torch.long)
        limit = memory_capacity[0:1].to(torch.long) if memory_capacity is not None else pool_rows
        active = (
            (live_rows.reshape(1).to(torch.int64) == 1)
            & slot_ok
            & (raw > 0)
            & (raw < limit)
            & (raw < pool_rows)
        )
        # Route inactive or out-of-range lanes to null sentinel row 0 so live rows 1..state_rows never mutate.
        return torch.where(active, raw, torch.zeros_like(raw)), active

    def run_encode() -> None:
        with torch.no_grad():
            state_idx, active = _active_state_idx()
            qlen = query_lengths[0:1]
            tokens = token_ids[:MAX_PROMPT_TOKENS].unsqueeze(0)
            prompt_embeds, cap_len = text_encoder(tokens, qlen)
            transformer.prefill_prefix_kv(
                prompt_embeds,
                cap_len,
                dest_k=state_views.k_cache,
                dest_v=state_views.v_cache,
                state_idx=state_idx,
                active=active,
            )
            noise = philox_randn(
                sampling_seed[0:1],
                (MAX_PATCH_TOKENS, LATENT_CHANNELS),
                dtype=torch.float32,
            )
            cur_lat = state_views.latents.index_select(0, state_idx)
            cur_len = state_views.cap_len.index_select(0, state_idx)
            state_views.latents.index_copy_(0, state_idx, torch.where(active.view(1, 1, 1), noise, cur_lat))
            state_views.cap_len.index_copy_(0, state_idx, torch.where(active.view(1), cap_len.to(torch.int32), cur_len))
            completion_writer.write(row_slot_ids, row_generations, live_rows, batch_capacity=1, row_valid=active)

    forwards: dict[str, object] = {f"encode_b1_{MAX_PROMPT_TOKENS}": run_encode}

    seen_patch_counts: set[int] = set()
    for width, height, _ in resolutions:
        pt = patch_tokens_for_resolution(width, height)
        if pt in seen_patch_counts:
            continue
        seen_patch_counts.add(pt)

        def _make_denoise(patch_tokens: int):
            def run_denoise() -> None:
                with torch.no_grad():
                    state_idx, active = _active_state_idx()
                    w = image_width[0:1].to(torch.long)
                    h = image_height[0:1].to(torch.long)
                    geom_ok = (
                        (w > 0)
                        & (h > 0)
                        & ((w % 32) == 0)
                        & ((h % 32) == 0)
                        & (((w // 16) * (h // 16)) == patch_tokens)
                    )
                    step_active = active & geom_ok
                    step_state_idx = torch.where(step_active, state_idx, torch.zeros_like(state_idx))
                    x_cur = state_views.latents.index_select(0, step_state_idx)[:, :patch_tokens, :]
                    k_c = state_views.k_cache.index_select(0, step_state_idx)
                    v_c = state_views.v_cache.index_select(0, step_state_idx)
                    cap_len = state_views.cap_len.index_select(0, step_state_idx)
                    x_next = transformer.denoise_step(
                        x_cur,
                        k_c,
                        v_c,
                        cap_len,
                        step_index[0:1],
                        step_count[0:1],
                        image_width[0:1],
                    )
                    state_views.latents[:, :patch_tokens, :].index_copy_(
                        0, step_state_idx, torch.where(step_active.view(1, 1, 1), x_next, x_cur)
                    )
                    completion_writer.write(
                        row_slot_ids, row_generations, live_rows, batch_capacity=1, row_valid=step_active
                    )

            return run_denoise

        forwards[f"denoise_b1_{pt}"] = _make_denoise(pt)

    for width, height, _ in resolutions:
        pt = patch_tokens_for_resolution(width, height)
        out_buf = buffers[f"rgba_{width}x{height}"]
        lat_h, lat_w = height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR

        def _make_decode(
            patch_tokens: int, h_lat: int, w_lat: int, target_w: int, target_h: int, target: torch.Tensor
        ):
            def run_decode() -> None:
                with torch.no_grad():
                    state_idx, active = _active_state_idx()
                    geom_ok = (image_width[0:1].to(torch.long) == target_w) & (
                        image_height[0:1].to(torch.long) == target_h
                    )
                    step_active = active & geom_ok
                    step_state_idx = torch.where(step_active, state_idx, torch.zeros_like(state_idx))
                    x_lat = state_views.latents.index_select(0, step_state_idx)[:, :patch_tokens, :]
                    latents = unpack_latents(x_lat, height_lat=h_lat, width_lat=w_lat)
                    rgba = vae.decode_to_rgba_u8(latents)
                    target.copy_(torch.where(step_active.view(1, 1, 1, 1), rgba, target))
                    completion_writer.write(
                        row_slot_ids, row_generations, live_rows, batch_capacity=1, row_valid=step_active
                    )

            return run_decode

        forwards[f"decode_b1_{width}x{height}"] = _make_decode(pt, lat_h, lat_w, width, height, out_buf)

    return forwards


def _state_row_counts(max_active: int) -> tuple[int, int, int]:
    """Return (slots, state_rows, pool_rows) sized from request_capacity(max_active)."""
    slots = request_capacity(max_active)
    state_rows = slots
    pool_rows = state_rows + 1  # row 0 is reserved null sentinel; live rows 1..state_rows
    return slots, state_rows, pool_rows


def _allocate_state_pool(
    state_rows: int,
    *,
    device: torch.device | str | int,
    core_storage=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate Helios-contract continuation ``state_pool`` and fixed ``memory_capacity``."""
    if type(state_rows) is not int or state_rows <= 0:
        raise ValueError(f"state_rows must be a positive integer, got {state_rows!r}")
    pool_rows = state_rows + 1  # row 0 is reserved null sentinel; live rows 1..state_rows
    if core_storage is not None:
        state_pool = core_storage.device_allocate(
            "state_pool",
            (pool_rows, STATE_ROW_BYTES),
            torch.uint8,
            group="STATE_ROWS",
            maximum=pool_rows,
            minimum=pool_rows,
        )
    else:
        state_pool = torch.zeros((pool_rows, STATE_ROW_BYTES), dtype=torch.uint8, device=device)
    memory_capacity = torch.tensor([pool_rows, 0], dtype=torch.int64, device=device)
    return state_pool, memory_capacity


def prepare(
    snapshot: Path,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load Qwen-Image-2.1-Turbo weights, capture diffusion CUDA graphs, and return PreparedModel."""
    snapshot = Path(snapshot).resolve()
    config = config or PreparationConfig()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    max_active = config.max_active
    slots, state_rows, pool_rows = _state_row_counts(max_active)

    with phase(progress, "Load Qwen-Image-2.1-Turbo weights"):
        text_encoder = load_qwen3_vl_text_encoder(
            snapshot / "text_encoder",
            device=device,
            dtype=config.text_encoder_dtype,
            max_seq_len=MAX_PROMPT_TOKENS,
            drop_idx=SYSTEM_PROMPT_DROP_TOKENS,
        )
        transformer = load_qwen_image21_transformer(
            snapshot,
            device=device,
            dtype=config.transformer_dtype,
            max_prefix_tokens=MAX_PREFIX_TOKENS,
        )
        vae = load_qwen_image21_vae_decoder(
            snapshot / "vae",
            device=device,
            dtype=config.vae_dtype,
        )

    weights_bytes = sum(
        p.numel() * p.element_size()
        for mod in (text_encoder, transformer, vae)
        for p in mod.parameters()
    )

    state_pool, memory_capacity = _allocate_state_pool(
        state_rows,
        device=device,
        core_storage=core_storage,
    )

    buffers: dict[str, torch.Tensor] = {
        "frame_index": torch.zeros((1,), dtype=torch.int32, device=device),
        "submission_sequence": torch.zeros((1,), dtype=torch.int64, device=device),
        "completion_records": torch.zeros((2, slots, COMPLETION_RECORD_FIELDS), dtype=torch.int64, device=device),
        "request_state_rows": torch.ones((slots, 1), dtype=torch.int32, device=device),
        "row_slot_ids": torch.zeros((slots,), dtype=torch.int32, device=device),
        "row_generations": torch.ones((slots,), dtype=torch.int64, device=device),
        "live_rows": torch.ones((1,), dtype=torch.int32, device=device),
        "sampling_seed": torch.tensor([42] * slots, dtype=torch.int64, device=device),
        "image_width": torch.full((slots,), 1024, dtype=torch.int32, device=device),
        "image_height": torch.full((slots,), 1024, dtype=torch.int32, device=device),
        "diffusion_step_count": torch.full((slots,), DEFAULT_STEPS, dtype=torch.int32, device=device),
        "diffusion_step_index": torch.zeros((slots,), dtype=torch.int32, device=device),
        "token_ids": torch.ones((MAX_PROMPT_TOKENS,), dtype=torch.int32, device=device),
        "query_lengths": torch.full((slots,), 24, dtype=torch.int32, device=device),
        "state_pool": state_pool,
        "memory_capacity": memory_capacity,
    }
    output_tensors: list[torch.Tensor] = []
    for width, height, _ in config.resolutions:
        out = torch.zeros((1, height, width, 4), dtype=torch.uint8, device=device)
        buffers[f"rgba_{width}x{height}"] = out
        output_tensors.append(out)

    state_views = _StateViews(state_pool)
    state_views.cap_len.fill_(16)
    completion_writer = DiffusionCompletionWriter(
        buffers["completion_records"],
        buffers["frame_index"],
        buffers["submission_sequence"],
        device=device,
    )

    signatures, model_contract = build_signatures_and_contract(
        resolutions=config.resolutions,
        input_vocabulary=text_encoder.config.vocab_size,
        max_prompt_tokens=MAX_PROMPT_TOKENS,
        state_row_bytes=STATE_ROW_BYTES,
    )
    forwards = _build_forwards(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        buffers=buffers,
        state_views=state_views,
        completion_writer=completion_writer,
        resolutions=config.resolutions,
    )

    session = PreparationSession(
        device=device,
        autotune=config.autotune_effort != "off",
        cache_dir=config.kernel_cache,
        compile_workers=config.compile_workers,
        namespace={"recipe": "qwen_image21", "resolutions": list(config.resolutions)},
    )
    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()

    compile_kinds = (
        ("diffusion_encode", "diffusion_denoise", "diffusion_decode")
        if config.compile_decoder
        else ()
    )
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
        compile_kinds=compile_kinds,
    )
    session.freeze()

    # Clear mutable buffers before export snapshot.
    state_pool.zero_()
    buffers["completion_records"].zero_()
    for out in output_tensors:
        out.zero_()
    torch.cuda.synchronize(device)

    template_path = Path(__file__).parent / "assets" / "chat_template.jinja"
    tok_dir = snapshot / "processor"
    if not (tok_dir / "tokenizer.json").exists():
        tok_dir = snapshot / "tokenizer"
    frontend = prepare_frontend(
        tok_dir,
        eos_token_ids=(),
        prompt_encoder="PROMPT_JINJA",
        encode_only=True,
    )
    assets = frontend_assets(
        tok_dir,
        prompt_encoder="PROMPT_JINJA",
        chat_template=template_path,
    )
    identity = _recipe_identity(snapshot, config)
    server_config = diffusion_server_config(
        model_id="Qwen-Image-2.1-Turbo",
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=MAX_PROMPT_TOKENS,
        state_rows=state_rows,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=("Qwen-Image-2.1-Turbo", "qwen-image-2.1-turbo"),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "weights_bytes": weights_bytes,
        "mapped_host_bytes": 0,
        "offloaded_bytes": 0,
        "continuation_bytes": state_pool.nbytes,
        "state_rows": state_rows,
        "preparation_state_rows": pool_rows,
        "preparation_state_bytes": pool_rows * STATE_ROW_BYTES,
        "pages": 0,
        "page_bytes": 0,
        "page_tokens": 0,
        "kv_bytes": 0,
        "graphs": len(graphs),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
        "compiled_decoder": config.compile_decoder,
    }

    zero_ranges = storage_ranges([buffers["completion_records"], *output_tensors])
    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        export_zero_ranges=zero_ranges,
        resources=(
            text_encoder,
            transformer,
            vae,
            state_pool,
            state_views,
            completion_writer,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
        ),
    )
