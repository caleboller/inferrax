<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Inferrax" width="360">
  </picture>
</p>

# Inferrax

Native Rust and Metal inference engine and OpenAI/Anthropic server for Apple Silicon. Reads MLX SafeTensors checkpoints directly via read-only `mmap` with no Python, MLX runtime, or `llama.cpp` dependency, and runs 95B-A7B MoE checkpoints in ~23 GiB of unified memory with zero macOS swap.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Benchmark comparison on Apple M5 Max comparing Inferrax against Apple MLX across Qwen4-35B-A3B, Mistral 5 95B-A7B throughput, peak memory footprint, and on-load quantization." width="740">
  </picture>
  <br><sub>Apple M5 Max (40-core GPU, 64 GiB, macOS 27.3, Metal 4.1). Short-prompt greedy decoding (128 output tokens), Mach <code>phys_footprint</code> peak memory. Full methodology, long-context sweeps (4K to 120K), and reproduction scripts are in <a href="BENCHMARKS.md">BENCHMARKS.md</a>.</sub>
</p>

> [!NOTE]
> Apple Silicon macOS only, inference-only. Developed and benchmarked on Apple M5 Max/Pro (Metal 4.1 NAX `tensor_ops::matmul2d`). Metal 4.0 and Metal 3.2 fallback paths (`simdgroup_matrix` batched prefill and resident GPU MoE) are tested locally via `EMLX_METAL_VERSION` and community M2 Pro reports (Issue #5); M1-M4 hardware coverage is still being hardened.

## Quick start

```bash
cargo build --release --locked

# Download any supported MLX checkpoint (Hugging Face cache snapshot symlinks work directly)
hf download mlx-community/Qwen3.5-9B-MLX-bf16

# Run a 95B-A7B MoE (46.55 GiB on disk) in ~23 GiB RAM on a 32-36 GiB Mac
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --cc 4 --port 8085

# Serve Qwen4-35B-A3B with MXFP4 DFlash2 speculative decoding (exact greedy parity)
./target/release/inferrax serve /path/to/Qwen4-35B-A3B-MLX-4bit \
  --draft /path/to/Qwen4-35B-A3B-Dflash2 --draft-format mxfp4 --cc 4 --port 8080

# Serve a dense BF16 checkpoint quantized on load to int8-row or nvfp4
./target/release/inferrax serve /path/to/Qwen3.5-9B-MLX-bf16 --quant nvfp4 --port 8080
```

Point any OpenAI client or Claude Code at the server:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=local claude
```

### Vision input (Qwen4 and Qwen3.5 VLMs)

Checkpoints that include a float vision tower (such as `Qwen4-35B-A3B-MLX-4bit` and `Qwen3.5-9B-MLX-bf16`) automatically enable native image encoding via Apple `ImageIO`/`CoreGraphics` (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF), a single-command-buffer Metal ViT encoder, and 3D interleaved MRoPE:

- **OpenAI** (`/v1/chat/completions`): `image_url` blocks with base64 `data:` URLs or local `file://` paths (remote HTTP URLs are not fetched).
- **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`): base64 `image` content blocks.
- Multi-turn image chats stay prefix-cached using hash-keyed multimodal prefix matching and a bounded LRU vision feature cache. Text-only checkpoints keep deterministic placeholders for image blocks.

---

## How bounded selective MoE residency works

Full-model loading on a 95B-A7B MoE checkpoint (`46.55 GiB` on disk, 512 routed experts per layer) takes **42.6 GiB** in Apple MLX, overflowing 32-36 GiB Macs and adding **+5.2 GiB** of swap even on a 64 GiB M5 Max. Each token only activates 10 of 512 experts (`1.95%`), and interactive sessions reuse a skewed working set.

1. **Zero eager expert loads**: SafeTensors shards are memory-mapped read-only. Shared weights default to `--quant native` (unmodified checkpoint weights) and can optionally be requantized on load (`--quant int8-row`, `mxfp8`, `nvfp4`, `mxfp4`, `int4-row`).
2. **Route-only prefill with overlapped I/O**: a ~0.8 ms Metal router dispatch selects the exact `top_k` expert IDs, launching multi-threaded storage reads for missing experts while GPU attention and shared FFNs execute in parallel.
3. **Hard-bounded SLRU GPU slab pool**: hot routed experts stay pinned in fixed-size Metal slabs; one-off prefill scans evict cleanly without touching macOS swap (`0 B` swap across all tested budgets and context lengths up to 120K).
4. **Fused Metal 4.1 NAX + verified speculation**: `quant_nax_hyb_128x64` prefill, 4-row SIMD `quant_simt_q512` decode, and target-verified DFlash2 or native MTP speculation with deferred state rollback.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
    <img src="docs/pipeline-light.png" alt="Inferrax execution pipeline from read-only SafeTensors mmap through route-only prefill, bounded SLRU GPU slab residency, and fused Metal 4.1 NAX + DFlash2/MTP speculative verification." width="880">
  </picture>
</p>

### 95B-A7B MoE memory profile (~23 GiB on 32-36 GiB Macs)

With `--quant mxfp4 --expert-cache-mib 19456`, total peak `phys_footprint` stays at **23.19 GiB** (`2.27 GiB` shared + `19.00 GiB` SLRU slabs + `1.92 GiB` FP16 KV/GDP/arenas). Tighter caps trade throughput smoothly instead of OOMing or swapping (`16 GiB` cap: `20.3 GiB` peak @ `52.8 tok/s`; `12 GiB` cap: `16.1 GiB` peak @ `25.5 tok/s`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.png">
    <img src="docs/memory-light.png" alt="Peak physical memory comparison for Mistral 5 95B-A7B showing Apple MLX at 42.6 GiB vs Inferrax bounded SLRU profiles from 16.1 GiB to 25.0 GiB against the 36 GiB M5 Pro GPU ceiling." width="840">
  </picture>
</p>

---

## CLI and telemetry HUD

`inferrax serve` includes an OpenAI + Anthropic HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health`), streaming thinking and tool-call parsers, rolling multi-checkpoint prefix caching, and a live Braille telemetry HUD (`--plain` for scrolling logs):

<p align="center">
  <img src="docs/hud-dark.gif" alt="Animated preview of inferrax serve live terminal telemetry deck showing throughput waveform, unified memory chart, subsystem gauges, and live streaming requests." width="820">
</p>

```bash
./target/release/inferrax chat /path/to/model --thinking high       # Interactive chat + /stats HUD
./target/release/inferrax inspect /path/to/model                    # Checkpoint scanner + dtype footprint
./target/release/inferrax generate /path/to/model "Hello" 32        # Direct greedy generation
./target/release/inferrax bench                                     # Verified resident Metal MoE microbenchmark
```

---

## Benchmarks

Measured on an **Apple M5 Max** (40-core GPU, 18-core CPU, 64 GiB unified memory, macOS 27.3, Metal 4.1), release builds, greedy decoding, Mach `phys_footprint` peak memory. Full details, 8-bit reference KLD, and reproduction commands are in **[BENCHMARKS.md](BENCHMARKS.md)** and [`benchmarks/compare.py`](benchmarks/compare.py).

### Short-prompt decode (41-token coding / 54-token chat, 128 output tokens)

**Qwen4-35B-A3B** (4-bit MoE, 35B total / 3B active):

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Peak Phys Footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5`, full load) | 81.5 tok/s | 55.4 ms | 84.9 tok/s | 65.4 ms | 19.72 GiB |
| **inferrax** (ordinary greedy) | **182.8 tok/s** *(2.2×)* | 71.0 ms | **181.1 tok/s** *(2.1×)* | 88.2 ms | **11.0-12.5 GiB** |
| **inferrax + DFlash2** (`mxfp4`, exact parity) | **274.9 tok/s** *(3.37×)* | 74.3 ms | **227.5 tok/s** *(2.68×)* | 92.7 ms | **12.51 GiB** |

**Mistral 5 95B-A7B** (MoE + MTP, 46.55 GiB on disk):

| Engine & Memory Profile | Warm Decode | Warm TTFT | MTP Acc | Peak Phys Footprint | Swap Added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5` + `omlx 0.8.8`, full load) | 58.8 tok/s | 72-82 ms | - | 42.62 GiB | +5.20 GiB |
| **inferrax** `mxfp4` + MTP (`12 GiB` cap) | 25.5 tok/s | 572 ms | 61.4% | **16.08 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`16 GiB` cap) | 52.8 tok/s | 253 ms | 61.2% | **20.32 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`19 GiB` cap, 32-36 GiB Macs) | **91.1 tok/s** *(1.55×)* | 166 ms | 66.4% | **23.19 GiB** | **0.00 GiB** |
| **inferrax** `mxfp4` + MTP (`28 GiB` cap, warm working set) | **160.1 tok/s** *(2.72×)* | 105 ms | 61.3% | **24.95 GiB** | **0.00 GiB** |

### Long-context prefill and decode (4K to 120K tokens, prefix cache disabled)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/long-context-dark.png">
    <img src="docs/long-context-light.png" alt="Long-context 4K to 120K prefill, decode, and peak memory comparison across inferrax, LM Studio (Splash 1.8.0 / oMLX 0.12.0), and Apple MLX on Qwen4-35B-A3B and Mistral 5 95B-A7B." width="880">
  </picture>
</p>

**Qwen4-35B-A3B** (Sparse QSA) vs Apple MLX (`mlx-vlm`) and LM Studio (`splash 1.8.0`, built-in DFlash2, `16.7-24.6 s` load vs `0.22 s` on `inferrax`):

| Prompt Tokens | Apple MLX `pp` / `tg` | **inferrax** `pp` / `tg` (`peak`) | **inferrax + DFlash2** `pp` / `tg` (`peak`) | LM Studio Splash `pp` / `tg` (`phys`) |
| ---: | ---: | ---: | ---: | ---: |
| 3,714 | 1,364 / 56.8 | **2,775** / **84.3** (**18.14 GiB**) | **3,428** / **112.8** (18.69 GiB) | 4,979 / 262.0 (22.52 GiB) |
| 15,168 | 1,935 / 44.6 | **2,847** / **99.6** (20.67 GiB) | **3,389** / **138.3** (21.20 GiB) | 4,350 / 178.8 |
| 30,497 | 1,985 / 53.9 | **3,075** / **97.5** (23.53 GiB) | **3,275** / **110.3** (24.24 GiB) | 4,231 / 223.5 |
| 61,347 | 1,550 / 20.1 | **3,075** / **87.2** (25.39 GiB) | **3,154** / **146.6** (25.89 GiB) | 3,588 / 212.3 (23.49 GiB) |
| 113,245 | *(not run)* | **2,766** / **97.9** (27.80 GiB, 0 B swap) | - | 3,422 / 237.6 |

**Mistral 5 95B-A7B** (`--quant mxfp4 --expert-cache-mib 19456 --lookahead 4`, `3.58 s` boot, `0 B` swap across the full sweep; LM Studio `omlx 0.12.0` refused to load at 55% because `48.88 GB > 37.02 GB` dynamic ceiling):
`3,464` tok (`pp 1,437 / tg 40.8`, `23.74 GiB`) · `13,940` tok (`pp 1,537 / tg 66.6`, `24.38 GiB`) · `27,936` tok (`pp 1,557 / tg 58.2`, `24.94 GiB`) · `56,126` tok (`pp 1,585 / tg 52.4`, `26.06 GiB`) · `103,602` tok (`pp 1,532 / tg 59.4`, `28.14 GiB`).

### On-load quantization quality vs true BF16 (`mlx-community/Qwen3.5-9B-MLX-bf16`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Full-vocabulary KL divergence, top-5/top-1 token agreement, and warm decode throughput across --quant formats against Apple MLX BF16 on Qwen3.5-9B-MLX-bf16." width="780">
  </picture>
</p>

Measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 261 full-vocabulary steps on the unquantized BF16 checkpoint **`mlx-community/Qwen3.5-9B-MLX-bf16`**, using **Apple MLX (`mlx 0.32.5`) BF16 logits** (`PPL 8.943`, `26.2 tok/s`) as the reference distribution. Tiny routers/gates, hyperconnection mixers, PLE, `.mtp.` layers, routed experts, and `lm_head` (under 4-bit formats) stay at native precision by default. See [BENCHMARKS.md](BENCHMARKS.md) for the additional 8-bit reference table on `Qwen4-35B-A3B-MLX-8bit`.

| Format (`--quant`) | Weight RAM | Peak Phys | Warm Decode | Mean KLD vs MLX BF16 | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` *(BF16, default)* | 14.79 GiB | 15.20 GiB | 27.1 tok/s | `0.00043` | 98.5% / 100.0% | 8.958 |
| `int8-row` | 7.41 GiB | 8.79 GiB | 54.3 tok/s | `0.00138` | 98.5% / 100.0% | 8.996 |
| `mxfp8` | 7.64 GiB | 9.04 GiB | 56.1 tok/s | `0.00415` | 98.1% / 100.0% | 9.009 |
| `nvfp4` *(native `lm_head`)* | 5.54 GiB | 5.92 GiB | **71.1 tok/s** | `0.04895` | 90.8% / 99.6% | 9.195 |
| `mxfp4` *(native `lm_head`)* | 5.33 GiB | 5.71 GiB | 65.8 tok/s | `0.07928` | 88.9% / 100.0% | 10.060 |
| `int4-row` *(native `lm_head`)* | 5.14 GiB | 5.52 GiB | 65.6 tok/s | `0.24249` | 79.7% / 96.9% | 11.890 |

*(Note on `llama.cpp`: `llama.cpp 2.89.0` requires GGUF rather than MLX SafeTensors and does not yet implement `mistral_large5`. `benchmarks/compare.py llama` includes an OpenAI SSE runner for GGUF checkpoints; see [BENCHMARKS.md](BENCHMARKS.md#llamacpp-comparison).)*

---

## Supported architectures

| Architecture | Execution path | Context, vision & speculation |
| --- | --- | --- |
| **Mistral Large 5** (`mistral_large5`) | Metal 4.1 NAX & Metal 3 prefill/decode: 3-stream wide residual, multi-step GDP, sparse-indexer MQA, clamped squared-ReLU MoE (including 2-bit routed experts) | Up to **131,072** tokens (DSA sparse indexer); native **MTP** |
| **Qwen4 MoE** (`qwen4_moe_text`) | 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, routed/shared MoE | Up to **1M** config limit via **Sparse QSA** (tested to 120K); **native ViT + 3D MRoPE**; **DFlash2** |
| **Qwen3.5 / Qwen3-Next** (`qwen3_5*`, `qwen3_next`) | Metal 4.1 single-CB execution (BF16, 8-bit, 4-bit, and Walsh-Hadamard 2-bit NAX prefill) | Dense BF16/quantized and hybrid MoE; **native ViT + 3D MRoPE** |

## Repository layout

- `src/quant.rs`, `native/quant.{metal,inc}` - 12-format weight quantization, dynamic activation quant, Metal 4.1 NAX and 4-row SIMD kernels.
- `src/vision.rs`, `native/vision.{metal,m}` - Apple `ImageIO`/`CoreGraphics` image decode, single-CB Metal ViT encoder, and 3D interleaved MRoPE.
- `src/experts.rs`, `src/checkpoint.rs` - read-only mmap SafeTensors loader (following HF cache symlinks), on-load requantization, and bounded SLRU GPU slab pool.
- `src/scheduler.rs`, `vendor/surgecore/` - eSurge continuous batching, rolling multi-checkpoint prefix cache with multimodal hashing, and speculative verification.
- `src/dflash2.rs`, `native/dflash2.{metal,inc}` - Rust/Metal DFlash2 draft model runtime with adaptive Dinkelbach depth sizing.
- `src/server.rs`, `src/ui.rs` - OpenAI/Anthropic HTTP/SSE server, tool/thinking parsers, and live terminal telemetry deck.
- `src/mistral5.rs`, `src/qwen4.rs`, `src/qwen35.rs`, `src/decoder.rs` - model execution graphs.

## Build & test

```bash
cargo test --release --locked -p surgecore        # Scheduler core tests
cargo test --release --locked                     # Full Rust + Metal GPU test suite (280 tests)
```

## License

`inferrax` is licensed under the **[MIT License](LICENSE)** (see [`vendor/surgecore`](vendor/surgecore/README.md) for the vendored scheduler crate's license).
