# Qwen-Image-2.1-Turbo (`qwen_image21`)

Native zero-KV Flare v0.7.4 image diffusion recipe for
[`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)
(pinned revision `fc13ba1986fcb905854dc8de2f52eee395f49b5b`).

## Architecture and serving contract

- **Text encoder (`Qwen3VLTextEncoder`):** 36-layer Qwen3-VL text backbone
  emitting layer-35 hidden states *before* `model.language_model.norm`,
  dropping the 14 leading fixed system-prompt tokens and right-padding to
  `MAX_PREFIX_TOKENS = 512` (128-aligned for SM120 FMHA additive masks).
- **DiT (`QwenImage21Transformer`):** 32-layer single-stream block-causal DiT
  with zero-centered `txt_in.text_norm` (`weight + 1`), single shared
  `modulation` (`4096 -> 16384`, scale-only + `tanh(gate)` residuals), dynamic
  3-axis RoPE `(16, 56, 56)`, one-shot `t = 0` prefix KV prefill stored in
  `STATE_ROWS` (`~260 MiB/row`), and 8-step distilled FlowMatch Euler
  denoising (`min_steps = max_steps = 8`).
- **VAE (`QwenImage21VaeDecoder`):** Pure-2D single-frame reduction of
  `AutoencoderKLQwenImage21` emitting native 4-channel `IMAGE_RGBA_U8`
  (`1024x1024` default, `1536x1024`, `1024x1536`).
- **Graphs:** 6 captured CUDA graphs (`encode_b1_512`, `denoise_b1_4096`,
  `denoise_b1_6144`, `decode_b1_{1024x1024,1536x1024,1024x1536}`) under
  zero-KV `DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, and `DIFFUSION_DECODE`.

## Qualification status and limitations

- **ABI floor & GPU topology:** Requires upstream Flare `>= v0.7.4` diffusion
  contracts (`DIFFUSION_*`, `STATE_ROWS`, `IMAGE_RGBA_U8`) and enforces
  single-GPU preparation (`world_size == 1`; multi-GPU requests raise
  `ValueError`).
- **SM120 qualification (`gb202-tp1`, BF16, official `flare 0.7.4`):**
  Qualified single-GPU export (`28 GiB` on disk, `~39 GiB` resident VRAM
  including `~11 GiB` graph capture pool, 6 CUDA graphs, `signatures_verified=True`),
  live `/v1/images/generations` serving across `1024x1024` (`2.62 s` warm,
  byte-identical cold/warm repeat), `1536x1024` (`4.49 s`), `1024x1536`
  (`4.52 s`), concurrent `max_concurrency=2` slot isolation (`max_concurrency > 1` serializes
  across `batch_capacity=1` graphs while maintaining per-slot state isolation;
  slot A byte-identical to single-request output, slot B distinct), malformed-size `HTTP 400` error
  handling, and golden `diffusers.QwenImage21Pipeline` parity (`24.56 dB` PSNR /
  `0.991728` cosine / `7.96` MAE on dense botanical foliage vs `33.70 dB` /
  `0.999220` cosine / `1.31` MAE on low-frequency architectural/sky scenes;
  the scene-dependent spread reflects BF16 attention and FP32-vs-BF16 Euler
  latent accumulation on fine foliage edges).
- **Limitations:** Text-to-image only (8-step distilled Turbo schedule).
  Image editing (`/v1/images/edits`) and SM103/SM121 qualification are tracked
  in `docs/TODO.txt`.
