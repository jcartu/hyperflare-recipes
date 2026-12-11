# Z-Image-Turbo

Native zero-KV image diffusion recipe for `Tongyi-MAI/Z-Image-Turbo` (6.15B
single-stream DiT, Qwen3-4B text encoder, Flux 16-channel VAE) targeting Flare
`>= 0.7.4` (`ModelContract` v3 diffusion graphs and `IMAGE_RGB_U8` output
readback).

## Architecture and Graph Topology

- **Text encoder (`Qwen3TextEncoder`)**: 35 of 36 layers (`hidden_states[-2]`,
  skipping layer 35 and final RMSNorm) with static `[1, 512]` capture and
  per-request dynamic `query_lengths` masking.
- **Transformer (`ZImageTransformer`)**: 30-layer single-stream DiT with
  2-layer `context_refiner` (run once during `diffusion_encode`) and 2-layer
  `noise_refiner` + 30 joint layers (run per step during `diffusion_denoise`),
  using 3-axis 3D RoPE `(t, h, w)` and shifted FlowMatch Euler stepping
  (`shift=3.0`, `noise_pred = -model_out`, default 8 steps, bounds `[1, 16]`).
- **VAE (`FluxVaeDecoder`)**: 16-channel Flux AutoencoderKL decoder producing
  contiguous `[1, H, W, 3]` `uint8` RGB buffers (`IMAGE_RGB_U8`).
- **Captured graphs (6 total)**:
  - `encode_b1_512` (`diffusion_encode`)
  - `denoise_b1_4096` (`diffusion_denoise`, `1024x1024`)
  - `denoise_b1_3840` (`diffusion_denoise`, shared by `1280x768` and `768x1280`)
  - `decode_b1_1024x1024` (default variant), `decode_b1_1280x768`,
    `decode_b1_768x1280` (`diffusion_decode`)
- **State pool (`STATE_ROWS`, zero KV pages)**: `state_rows + 1` rows (row `0`
  sentinel, `4,980,992` bytes per row = FP32 latents + BF16 refined caption +
  int32 caption length).

## Runtime Requirement and Preparation

Requires `flare >= 0.7.4` (`NVIDIA/hyperflare-inference` v3 diffusion contract).

```bash
ignition export z-image-turbo --output /path/to/z-image-turbo-core
flare run /path/to/z-image-turbo-core --port 8080
```

## Qualification Status

- **Single-GPU SM120 (RTX PRO 6000 Blackwell)**: Qualified end-to-end
  (preparation, core export, golden `diffusers` `ZImagePipeline` parity, and
  live `flare 0.7.4` `/v1/images/generations` serving across `1024x1024`,
  `1280x768`, and `768x1280`).
- **Multi-GPU / TP and SDPA FlashAttention mask path**: Untested / tracked in
  `docs/TODO.txt`.
