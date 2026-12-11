# FLUX.1-schnell (`flux_schnell`)

Native zero-KV Flare v0.7.4 image diffusion recipe for
`black-forest-labs/FLUX.1-schnell` (`FluxPipeline`, single-GPU `TP=1`).

## Architecture & Captured Graphs

- **Text Encoders**: T5-XXL (24 layers, `d_model=4096`, `MAX_PROMPT_TOKENS=256`,
  unscaled bidirectional attention) + CLIP-L (12 layers, `d_model=768`,
  QuickGELU, causal attention, first-EOS pooled output).
- **On-Device CLIP-BPE Transcoder**: `T5ToClipBpeTranscoder` reconstructs CLIP-L
  token IDs (`[B, 77]`) directly from raw T5 SentencePiece IDs inside the
  captured `DIFFUSION_ENCODE` CUDA graph via a vectorized open-addressed BPE
  merge hash table (zero host syncs, ASCII-exact for words up to 28 UTF-8
  bytes; runs longer than 28 bytes truncate at `_MAX_WORD_LEN=28`).
- **DiT Denoiser**: `FluxTransformer2D` (19 double + 38 single blocks, 3D RoPE
  over axes `(16, 56, 56)`, FlowMatch Euler `denoise_step`, default 4 steps,
  configurable 1..8 steps).
- **VAE Decoder**: 16-channel FP32 `FluxVaeDecoder` outputting contiguous
  `IMAGE_RGB_U8` (`[1, H, W, 3]`) via `OutputReadback`.
- **Per-Request Continuation State**: `STATE_ROWS` pool (`state_rows + 1` rows;
  row 0 is the Helios null sentinel, `3,147,264` bytes/row).
- **Captured Graph Set (6 graphs)**:
  - `encode_b1_256` (`diffusion_encode`)
  - `denoise_b1_4096`, `denoise_b1_3840` (`diffusion_denoise`)
  - `decode_b1_1024x1024` (default), `decode_b1_1280x768`, `decode_b1_768x1280`
    (`diffusion_decode`)

## Preparation & Serving

```bash
ignition export flux-schnell --output /path/to/export
flare run /path/to/export/models/FLUX.1-schnell/gb202-tp1-* --port 8000
```

Supports single-GPU (`world_size=1`) preparation only; `ignition bench` is not
implemented for this zero-KV diffusion recipe.

## Qualification Status & Limitations

- **SM120 Qualification**: Single-GPU SM120 (`gb202-tp1`, BF16 transformer
  and text encoders, FP32 VAE) exported and served via official Flare v0.7.4
  (`6` captured graphs, `signatures_verified = true`):
  - Golden `diffusers` `FluxPipeline` parity at `1024x1024` (4 steps, `seed=42`,
    matched `philox_randn` initial latents): `PSNR = 21.89 dB`,
    `cosine = 0.988434`, `MAE = 11.36 / 255`.
  - Live `flare run` `POST /v1/images/generations` verified across `1024x1024`
    (cold, warm, and concurrent `c=2`, byte-identical for matching seed),
    `1280x768`, `768x1280`, and invalid-size `HTTP 400` error handling.
- **Untested & Remaining Paths**: `1280x768` and `768x1280` are live-served
  without golden `diffusers` parity numbers yet. Measuring `1280x768` and
  `768x1280` golden parity, evaluating `compiled_forwards=True`, multi-GPU
  sharding, and splitting runs longer than 28 UTF-8 bytes in `clip_bpe.py`
  are tracked in `docs/TODO.txt`.
- **CLIP-BPE Per-Word Cap**: Contiguous runs exceeding `_MAX_WORD_LEN = 28`
  UTF-8 bytes (such as very long unspaced words or >9 contiguous CJK characters)
  truncate at byte 28 and drop the trailing `</w>` marker.
