# DeepSeek V4 and V4.1 recipes

Both recipes use native programmatic Rust prompt encoders (`deepseek-recipe` in
Helios, tokenizer asset only, atomic `<｜deepseek_image｜>` token ID `129264`),
defaulting to thinking enabled with `high` effort (`low`, `high`, `xhigh`,
`max`; rejecting `drop_thinking`, assistant continuation, and
`add_generation_prompt=false`). DeepSeek V4.1 also accepts integer scores
`1..=100` in `reasoning_effort` (prompt hint, not a token budget).

## `deepseek41` (`deepseek-v4.1-flash`)

- **Checkpoint and topology:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (475.2 GiB
  stored / 285.5 GiB device, 1,048,576-token context, 128-token logical pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`). Supports TP3, TP4,
  TP6 (plus TP1 and TP2 with `--enable-offload`, and explicit SM103 TP1). When a
  snapshot-local TrellisMX sidecar (`trellismx_tp{W}/` or canonical
  `trellismx_tp2/` resharded on the fly for `W` in `{1, 2, 3, 4, 6}`) is present,
  resident TP2 is also supported without `--enable-offload`, and unified multi-TP
  exports share canonical TrellisMX atoms across resident and offloaded topologies.
  TP3 splits 2,304-wide experts cleanly into 768-wide shards, pads 8 attention
  output groups to 9 (zero query/output weights on rank 2's extra group), and
  shards vocabulary into 43,136-row slices (excluding 128 padded logits before
  sampling).
- **Engram tables:** 188.8 GiB stored once in the core in checkpoint row order
  (each host holds the full table; local ranks share reader/cache; TP4 assigns
  2 bigram, 2 trigram, and 2 four-gram heads round-robin per rank; TP3 divides
  24 heads evenly). Disk delivery defaults on; `--embedding-table-resident-scales`
  defaults on discrete GPUs and off on unified memory (additive to row cache);
  `--embedding-table-storage ram` loads full tables into host RAM. Engram
  n-grams do not cross image boundaries.
- **Precision, scales, and MLA:** Target vocabulary head stays BF16 weights with
  FP32 logits. `--expert-scale-compression` defaults to `csf` (shared expansion
  scratch, ~3% conservative weight reduction estimate; pass `native` to keep
  uncompressed scales). `--mla-compute-mode` defaults to `bf16` (`auto` lets
  b12x select arithmetic while preserving packed KV).
- **Speculation (`dspark` / `dfly2`):** Defaults to DSpark (7 drafts, 128-row
  packed target cap, 64-graph budget; `--speculative-method dfly2` selects
  DFLY2, max 5 drafts, required for `--draft-body-quantization`). Independent
  draft head overrides: `--draft-head-quantization nvfp4|mxfp8` (retains target
  BF16 head; extra quantized copy not in initial weight estimate) and
  `--markov-head-quantization nvfp4|fp8` (row-scaled E4M3 with FP32 scales).
  Re-export fresh weights when first changing head quantization.
- **Recipe-specific options (`DeepSeek41Parameters`):**
  - `--packed-prefill`: prepares up to four text-only `TerminalPrefill` shapes
    (`W_req <= 128`, `P <= 2,048`, executing all 40 layers without bounded
    decoder-suffix truncation; see
    [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md)).
  - `--vocabulary-parallel-sampling`: keeps proposal/verification probabilities
    on vocabulary-owning ranks (admits TP2, TP4, and TP6, plus TP3 on
    cross-host SM121 RoCE or when PCIe `DcpAllToAll` supports TP3; also admits
    TP1 with `--enable-offload` for non-DFly2 unified exports, where TP1
    executes single-GPU full-vocabulary sampling while retaining the
    vocabulary-parallel `markov_head` LCM partition layout). Requires positive
    draft depth, BF16 or FP8 Markov weights (rejects NVFP4 Markov), and
    disabled top-k/top-p/min-p. Changes Markov partition layout (needs fresh
    weight export). Qualified at TP4 concurrency 1; TP2 and higher concurrency
    remain open in [docs/TODO.txt](../TODO.txt).
  - `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill (and
    sequence-parallel attention when both are set; `--row-shard-attention`
    requires `--row-shard-prefill`). Admits TP2 and TP4 on SM120/SM121, plus TP3
    when cross-host SM121 RoCE or PCIe `DcpAllToAll` TP3 support is available.
    Rejected on standalone `--enable-offload` runs; permitted on unified
    `--enable-offload` exports where offloaded entries strip `--row-shard-prefill`
    and `--row-shard-attention` while resident entries retain them. Qualified for
    text serving at TP4 on single-host SM120 PCIe; SM103, SM121, TP2, TP3, TP6,
    RoCE, vision, and scored prefill remain open in [docs/TODO.txt](../TODO.txt).
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--steering-sidecar PATH`: removes a layer direction from attention and
    shared-expert outputs scaled by `core_parameters.steering_scale` in `[0, 1]`
    (unsupported on reference SM103 preparation).
  - `--lora PATH` (repeatable): loads PEFT adapters for `self_attn.q_a_proj`,
    `kv_a_proj_with_mqa`, `q_b_proj`, `o_proj`, and
    `mlp.shared_experts.{gate,up,down}_proj`. The `o_proj` delta maps the
    flattened, inverse-rotated attention heads to hidden states; it does not
    adapt either factor of the grouped base projection individually. Routed
    expert adapters, row-sharded prefill/attention, and reference SM103
    preparation are not supported with `--lora`.
    Shared `MIXED` batch preparation rejects LoRA inputs rather than discarding their submission-row selectors.
    With DSpark or DFly2, the selected adapter and scale apply to target
    verification, not to draft projections. Proposals still use context from
    the adapted target. Draft acceptance rates and native speculative output
    parity with these adapters have not been qualified.
    The parent plan pins ordered adapter content digests before starting tensor-parallel
    ranks. Each rank checks the bytes it loaded against that plan. Combining deployments
    requires the same members in selector order, independent of tensor-parallel width and paths.
    A change in bank membership does not by itself prevent base-weight reuse.
    Adapter files contain complete A/B pairs at checkpoint widths. The 32,768
    `q_b_proj` outputs and `o_proj` inputs follow the base weights' eight
    groups of 4,096 features. TP3 allocates three groups per rank (one padding
    group on rank 2); TP6 allocates two per rank (ranks 4 and 5 own only
    padding). Preparation zeros the corresponding B rows or A columns, not
    the replicated factor. Shared-expert width 2,304 divides without padding.
  - `--lora-device-slots N`: zero or sufficient slots keep the bank resident.
    A smaller positive capacity must fit `min(max_concurrency, adapter_count)`
    and uses demand transfers. The recipe issues no advisory adapter prefetch.
    On a single host, tiered adapters use PCIe all-reduce for prefill because
    Helios cannot combine peer DMA copy nodes with adapter transfer channels.
    Resident adapters retain DMA eligibility; cross-host ranks retain RoCE.
    The effective slot count distinguishes core and compiled-forward identities.
    LoRA execution disables concurrent query projection, fused query RoPE,
    fused inverse-RoPE MXFP8 `W_O` prefill epilogue, fused SwiGLU/down
    projection, shared-expert overlap, and pipelined FFN per layer and
    targeted site (LoRA-free layers retain those fast paths).
    Adapter packing has CPU coverage; native serving parity and the throughput
    cost of these execution choices are unqualified.
- **DGX Spark TP3 note:** On GB10, TP3 with concurrency 32, 4 image slots, 7
  DSpark drafts, BF16 MLA, and CSF scales uses ~104.7 GiB/rank before cache
  backing; serve with `--memory-limit=-1G` (a 4 GiB reserve leaves insufficient
  memory for continuation rows).

## `deepseek4` (`deepseek-v4-flash`)

- **Checkpoint and topology:** `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`
  (149.4 GiB stored / 149.3 GiB device, TP2/TP4, 1,048,576-token context,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Includes vision
  and checkpoint-integrated DSpark (5 drafts, packed 128-row cap, 64-graph
  budget); no offloaded Engram tables. Rejects numeric `reasoning_effort`.
- **Cache layout:** 256-token logical pages (64 C4 latent records + FP8
  retrieval index, or two C128 dense-history records; FP8/BF16 payloads with
  scale footer). Legacy 128-token V4 cores are incompatible and must be
  re-exported. Bidirectional image spans stay within one prefill chunk.
- **DGX Spark TP2:** Exceeds one Spark's DRAM; runs TP2 or TP4 across Sparks
  over RoCEnante. At TP2 concurrency 16 with 8,192-token chunks on GB10, fixed
  allocations take 85.3 GiB/rank with 14.4 GiB KV cache at the 4 GiB reserve
  (image requests and four-Spark TP4 are unqualified on GB10).
- **Flags:** `--draft-head-quantization`, `--markov-head-quantization`, and
  `--no-stream-overlap`.
