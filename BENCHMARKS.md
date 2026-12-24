# inferrax Benchmarks

All numbers below were measured on Apple Silicon hardware using release builds (`cargo build --release --locked --offline`), greedy decoding, and macOS Mach physical memory footprint (`task_vm_info.phys_footprint` / `/usr/bin/time -l peak memory footprint`), with no Python or MLX runtime inside `inferrax`.

## Test Hardware & Software

- **Machine**: Apple M5 Max (40-core GPU, 18-core CPU, 64 GiB unified memory)
- **OS / GPU**: macOS 27.3, Metal 4.1 (NAX `tensor_ops::matmul2d` enabled)
- **inferrax**: v0.1.0, Rust + native Metal Shading Language + Objective-C bridge
- **Apple MLX**: `mlx 0.32.5`, `mlx-vlm 0.8.3`, `mlx-lm 0.32.3.dev9`, `omlx 0.8.8`
- **llama.cpp**: `2.89.0` (commit `b4db4eb`, Apple Metal + AdvSIMD) - see [llama.cpp comparison](#llamacpp-comparison)

Reproduce short-prompt sweeps with [`benchmarks/compare.py`](benchmarks/compare.py) and KLD sweeps with [`examples/quant_kld.rs`](examples/quant_kld.rs).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Inferrax vs Apple MLX Animated Benchmark Comparison" width="740">
  </picture>
</p>

<p align="center">
  <img src="assets/benchmark_throughput.svg" alt="Inferrax vs Apple MLX Decode Throughput" width="100%"/>
</p>

---

## Short-Prompt Decode Benchmarks (128 Output Tokens)

### Model 1: Qwen4-35B-A3B (4-bit MoE, 35B total / 3B active)

- **Checkpoint**: `Qwen4-35B-A3B-MLX-4bit` (affine 4-bit group-64, BF16 scales/biases, 40 layers, hybrid GatedDeltaNet + GQA + hyperconnections + PLE)
- **Draft model (speculative rows)**: `Qwen4-35B-A3B-Dflash2`, quantized on-load to **MXFP4** (`135.9 MiB` weights), adaptive Dinkelbach depth sizing, bit-exact greedy parity verified against ordinary `inferrax`
- **Workload**: Short-prompt decode (41-token coding prompt and 54-token chat prompt, 128 output tokens each, warm weights with fresh KV/recurrent state per trial)

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Peak Phys Footprint | vs Apple MLX (Coding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple MLX** (`mlx 0.32.5`, greedy, full model) | 81.5 tok/s *(79.6-83.4)* | 55.4 ms | 84.9 tok/s *(83.3-86.5)* | 65.4 ms | **19.72 GiB** | 1.00× |
| **inferrax** (ordinary greedy, bounded MoE cache) | **178.3-182.8 tok/s** | 71.0-73.0 ms | **177.9-181.1 tok/s** | 88.2-89.3 ms | **11.03-12.51 GiB** | **2.21× faster**, **37-44% less RAM** |
| **inferrax + DFlash2** (`mxfp4`, adaptive depth) | **274.9 tok/s** *(68.9% acc)* | 74.3 ms | **227.5 tok/s** *(63.5% acc)* | 92.7 ms | **12.51 GiB** | **3.37× faster**, **37% less RAM** |

*Reference point*: LM Studio 0.4.31 Splash 1.8.0 + DFlash2 on the same machine and 128-token coding workload measured **258.4 tok/s** median (242-286 tok/s range); `inferrax + DFlash2` reaches **274.9 tok/s** warm at **12.51 GiB** peak footprint.

### Model 2: Mistral 5 95B-A7B (MoE + MTP, 95B total / 7B active)

- **Checkpoint**: Mistral Large 5 architecture (`mistral_large5`, 40 layers, 512 routed experts/layer, 10 active/token, hybrid multi-step GDP + sparse-indexer MQA + 3-stream wide residual + native MTP head), **46.55 GiB on disk** (`1,753` tensors)
- **Workload**: Short-prompt Python Dijkstra coding prompt (`max_tokens=128`, greedy decoding, OpenAI SSE streaming via `inferrax serve` vs direct `omlx` / `mlx 0.32.5` generation)

| Engine & Memory Profile | Warm Decode | Warm TTFT | Cold TTFT / Load | MTP Acc | Peak Phys Footprint | macOS Swap Delta | Fits 32-36 GiB Mac? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple MLX** (`mlx 0.32.5` + `omlx 0.8.8`, full model) | 58.8 tok/s *(57.4-60.1)* | 72.5-82.0 ms | 33.3 s / 10.95 s | - | **42.62 GiB** | **+5.20 GiB** | **No** *(exceeds GPU budget)* |
| **inferrax** `MXFP4` + MTP (`12 GiB` expert cap) | 25.5 tok/s | 572 ms | 0.98 s / 3.0 s | 61.4% | **16.08 GiB** | **0.00 GiB** | Yes *(even 24 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`16 GiB` expert cap) | 52.8 tok/s | 253 ms | 1.60 s / 3.0 s | 61.2% | **20.32 GiB** | **0.00 GiB** | Yes *(24-32 GiB Mac)* |
| **inferrax** `MXFP4` + MTP (`19 GiB` cap, ~23 GiB profile) | **91.1 tok/s** *(89.6-91.1)* | 166 ms | 1.62 s / 3.0 s | 66.4% | **23.19 GiB** | **0.00 GiB** | **Yes (32-36 GiB Macs)** |
| **inferrax** `MXFP4` + MTP (`28 GiB` cap, warm working set) | **160.1 tok/s** *(158.0-160.1)* | 105 ms | 1.57 s / 3.0 s | 61.3% | **24.95 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB Mac)** |
| **inferrax** `NVFP4` + MTP (`28 GiB` cap, warm working set) | **145.8 tok/s** *(145.0-145.8)* | 112 ms | 1.74 s / 3.4 s | 56.0% | **24.96 GiB** *(21.0G experts)* | **0.00 GiB** | **Yes (36 GiB Mac)** |

### On-load Quantization Scaling (Mistral 5 95B-A7B, warm target bench)

<p align="center">
  <img src="assets/quant_scaling.svg" alt="On-load Metal 4.1 Weight Quantization Scaling" width="100%"/>
</p>

| Shared Weight Format (`--quant`) | Shared Weight RAM | Ordinary Decode (`lookahead=0`) | MTP Decode (`lookahead=3`) |
| --- | ---: | ---: | ---: |
| `bf16` | ~9.0 GiB | 42.7 tok/s | 103.7 tok/s |
| `native` *(default)* | 4.31 GiB | 72.6 tok/s | 140.8 tok/s |
| `nvfp4` *(native `lm_head`)* | 2.76 GiB | 106.4 tok/s | 171.1 tok/s |
| `mxfp4` *(native `lm_head`)* | 2.67 GiB | 111.3 tok/s | 160.1-171.0 tok/s |
| `int4-row` *(native `lm_head`)* | 2.57 GiB | **117.5 tok/s** | **175.0 tok/s** |

*(DRAM-ring microbenchmark `examples/quant_ratio`: 4-bit formats reach **3.3×-4.5×** speedup over FP16 at `M=1` at `430-473 GB/s` effective bandwidth, and **1.4×-1.6×** over FP16 at `M=512` via Metal 4.1 NAX `128×64` kernels at `76-92 TFLOPS`.)*

---

## Long-Context Prefill (`pp`) & Decode (`tg`) Benchmarks (4K to 120K Tokens)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/long-context-dark.png">
    <img src="docs/long-context-light.png" alt="Long-context 4K to 120K prefill, decode, and peak memory comparison across inferrax, LM Studio (Splash 1.8.0 / oMLX 0.12.0), and Apple MLX on Qwen4-35B-A3B and Mistral 5 95B-A7B." width="900">
  </picture>
</p>

All long-context runs disable prefix caching (`--prefix-cache-entries 0` on `inferrax`, unique per-length prompt salts on LM Studio with `cached_tokens=0` verified, `temperature=0.0`, 64 generated tokens) so every point measures a full fresh prefill and decode pass.

### Qwen4-35B-A3B (Sparse QSA) vs Apple MLX & LM Studio Splash (`4K` to `120K`)

- **Apple MLX** (`mlx-vlm 0.8.3` / `mlx 0.32.5`): external PLE loader (`cache_rows=0`), `mx.set_cache_limit(256 << 20)`, 2048-token prefill chunks.
- **LM Studio** (`splash 1.8.0`, default load `-c 131072`): loads in `16.7-24.6 s` at `22.52-23.49 GiB` Mach `phys_footprint` with built-in DFlash2 speculation enabled.
- **inferrax**: loads in `0.22 s`, warm `--expert-cache-mib 20480` for `4K-64K` and `--expert-cache-mib 16384` for `120K`, `0 B` swap across all points.

| Prompt Tokens | Apple MLX `pp` (TTFT) / `tg` | **inferrax** `pp` (TTFT) / `tg` (`peak`) | **inferrax + DFlash2** `pp` (TTFT) / `tg` (`peak`) | LM Studio Splash 1.8 `pp` (TTFT) / `tg` (`phys`) |
| ---: | ---: | ---: | ---: | ---: |
| 3,714 | 1,364 (2.72 s) / 56.8 | **2,775** (1.34 s) / **84.3** (**18.14 GiB**) | **3,428** (1.08 s) / **112.8** (18.69 GiB) | 4,979 (0.75 s) / 262.0 (22.52 GiB) |
| 15,168 | 1,935 (7.84 s) / 44.6 | **2,847** (5.33 s) / **99.6** (20.67 GiB) | **3,389** (4.48 s) / **138.3** (21.20 GiB) | 4,350 (3.49 s) / 178.8 |
| 30,497 | 1,985 (15.36 s) / 53.9 | **3,075** (9.92 s) / **97.5** (23.53 GiB) | **3,275** (9.31 s) / **110.3** (24.24 GiB) | 4,231 (7.21 s) / 223.5 |
| 61,347 | 1,550 (39.59 s) / 20.1 | **3,075** (19.95 s) / **87.2** *(4.3×)* (25.39 GiB) | **3,154** (19.45 s) / **146.6** *(7.3×)* (25.89 GiB) | 3,588 (17.11 s) / 212.3 (23.49 GiB) |
| 113,245 | *(not run)* | **2,766** (40.95 s) / **97.9** (27.80 GiB, 0 swap) | - | 3,422 (33.10 s) / 237.6 |

### Mistral 5 95B-A7B (`4K` to `120K`, DSA Sparse Attention + MTP, 19 GiB Cap)

Measured with `--quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --lookahead 4` (`3.58 s` cold boot, `0 B` macOS swap added across every length). On the exact same 64 GiB M5 Max, **LM Studio (`omlx 0.12.0`) refused to load this checkpoint at 55%** (`48.88 GB` exceeds the `37.02 GB` dynamic memory ceiling).

| Prompt Tokens | Prefill `pp` | TTFT | Decode `tg` | MTP Acc | Peak Phys Footprint | macOS Swap Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,464 | **1,437.2 tok/s** | **2.41 s** | 40.8 tok/s | 52.8% | 23.74 GiB | 0.0 MiB |
| 13,940 | **1,537.1 tok/s** | **9.07 s** | 66.6 tok/s | 52.8% | 24.38 GiB | 0.0 MiB |
| 27,936 | **1,557.3 tok/s** | **17.94 s** | 58.2 tok/s | 52.8% | 24.94 GiB | 0.0 MiB |
| 56,126 | **1,584.7 tok/s** | **35.42 s** | 52.4 tok/s | 52.5% | 26.06 GiB | 0.0 MiB |
| 103,602 | **1,532.4 tok/s** | **67.61 s** | 59.4 tok/s | 53.5% | 28.14 GiB | 0.0 MiB |

---

## Quantization Quality & Cross-Engine Fidelity (Full-Vocabulary KLD & Perplexity)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Full-vocabulary KL divergence, top-5/top-1 agreement, and warm decode throughput across --quant formats against Apple MLX BF16 on Qwen3.5-9B-MLX-bf16." width="800">
  </picture>
</p>

All KLD tables below are measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 261 next-token full-vocabulary probability distributions (`log_softmax` in `f64`). By default, routers/gates, hyperconnection mixers, PLE, QSA indexers, `.mtp.` layers, routed experts, and `lm_head` (under 4-bit formats) remain at native checkpoint precision.

### 1. True Unquantized BF16 Reference (`mlx-community/Qwen3.5-9B-MLX-bf16`)

Reference distribution $P$ = **Apple MLX (`mlx 0.32.5`) BF16** step-by-step logits on the exact same unquantized BF16 checkpoint (`PPL = 8.943`, `26.2 tok/s`). Warm decode throughput measured via `inferrax serve` (128 output tokens, greedy).

| Format (`--quant`) | Weight RAM | Peak Phys | Warm Decode | Mean KLD (vs MLX BF16) | Mean KLD (vs inferrax BF16) | p95 / Max KLD (vs MLX) | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple MLX BF16 *(ref)* | - | - | 26.2 tok/s | `0.00000` | - | `0.00000` / `0.00000` | 100.0% / 100.0% | 8.943 |
| `native` *(BF16, default)* | 14.79 GiB | 15.20 GiB | 27.1 tok/s | `0.00043` | `0.00000` | `0.00123` / `0.00571` | 98.5% / 100.0% | 8.958 |
| `int8-row` | 7.41 GiB | 8.79 GiB | 54.3 tok/s | `0.00138` | `0.00095` | `0.00452` / `0.01154` | 98.5% / 100.0% | 8.996 |
| `mxfp8` | 7.64 GiB | 9.04 GiB | 56.1 tok/s | `0.00415` | `0.00385` | `0.01372` / `0.04700` | 98.1% / 100.0% | 9.009 |
| `nvfp4` *(native `lm_head`)* | 5.54 GiB | 5.92 GiB | **71.1 tok/s** | `0.04895` | `0.04945` | `0.14695` / `0.75115` | 90.8% / 99.6% | 9.195 |
| `mxfp4` *(native `lm_head`)* | 5.33 GiB | 5.71 GiB | 65.8 tok/s | `0.07928` | `0.07837` | `0.29681` / `0.67429` | 88.9% / 100.0% | 10.060 |
| `int4-row` *(native `lm_head`)* | 5.14 GiB | 5.52 GiB | 65.6 tok/s | `0.24249` | `0.24209` | `0.82820` / `4.91569` | 79.7% / 96.9% | 11.890 |

### 2. 8-Bit MoE Reference (`lmstudio-community/Qwen4-35B-A3B-MLX-8bit`)

Reference distribution $P$ = **`Qwen4-35B-A3B-MLX-8bit`** unmodified (`native`, `PPL = 5.693`, `expert_cache = 20480 MiB`). The final row evaluates the separate offline 4-bit checkpoint (`Qwen4-35B-A3B-MLX-4bit`, where routed experts, PLE, and attention are all 4-bit) against the same 8-bit reference logits.

| Checkpoint & Format (`--quant`) | Shared RAM | Mean KLD | p95 KLD | Max KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-MLX-8bit` `native` *(ref)* | 2.30 GiB | `0.00000` | `0.00000` | `0.00000` | 100.0% / 100.0% | 5.693 |
| `Qwen4-35B-A3B-MLX-8bit` `int8-row` | 2.20 GiB | `0.04691` | `0.13932` | `2.81578` | 93.1% / 99.6% | 5.740 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp8` | 2.25 GiB | `0.05308` | `0.11204` | `4.05190` | 93.1% / 99.2% | 5.836 |
| `Qwen4-35B-A3B-MLX-8bit` `nvfp4` *(native `lm_head`)* | 1.71 GiB | `0.09119` | `0.31764` | `4.30744` | 85.4% / 98.9% | 5.916 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp4` *(native `lm_head`)* | 1.67 GiB | `0.11194` | `0.42982` | `1.24913` | 85.4% / 98.5% | 5.971 |
| `Qwen4-35B-A3B-MLX-8bit` `int4-row` *(native `lm_head`)* | 1.64 GiB | `0.49209` | `1.98311` | `4.26021` | 75.1% / 92.7% | 7.787 |
| `Qwen4-35B-A3B-MLX-4bit` `native` *(offline 4-bit ckpt)* | 1.24 GiB | `0.65684` | `2.82442` | `8.12706` | 73.2% / 93.5% | 8.985 |

### 3. Cross-Engine Fidelity on 4-bit Qwen4 (`Qwen4-35B-A3B-MLX-4bit` vs Apple MLX)

Both engines load the exact same `Qwen4-35B-A3B-MLX-4bit` checkpoint on disk. Here "Apple MLX FP32" and "Apple MLX BF16" refer to Apple MLX's compute/activation dtype when running that 4-bit checkpoint (not an unquantized BF16 model).

| Engine & Config | Mean KLD vs MLX FP32 compute | Top-1 / Top-5 vs MLX FP32 | PPL |
| --- | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5`, step-by-step FP32 compute, ref) | `0.00000` | 100.0% / 100.0% | 8.855 |
| **inferrax** `native` (`--kv-cache fp32`) | **`0.01862`** | **94.3% / 100.0%** | 8.808 |
| **inferrax** `native` (`--kv-cache fp16`, default) | **`0.02029`** | **93.1% / 100.0%** | 8.985 |
| Apple MLX (`mlx 0.32.5`, default batch BF16 compute) | `0.06750` | 90.4% / 100.0% | 8.990 |

Reproduce KLD on any supported checkpoint:

```sh
cargo run --release --locked --example quant_kld -- \
  /path/to/checkpoint native,int8-row,mxfp8,nvfp4,mxfp4,int4-row 16384
```

---

## How `inferrax` Hosts a 95B-A7B MoE in ~23 GiB (32-36 GiB Macs)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.png">
    <img src="docs/memory-light.png" alt="95B-A7B MoE Memory Residency Breakdown vs 36 GiB M5 Pro GPU Ceiling" width="840">
  </picture>
</p>

A 95B-A7B MoE checkpoint takes **46.55 GiB** on disk. Full-model loading in Apple MLX peaks at `42.62 GiB` (`+5.2 GiB` swap on a 64 GiB M5 Max) and cannot fit in the GPU wired budget of 24-36 GiB Macs.

`inferrax` holds the same 95B checkpoint inside **23.19 GiB** (or **20.32 GiB** in tight mode) with **zero swap** using four mechanisms:

1. **Bounded Selective MoE Expert Residency (SLRU Slab Pool)**: SafeTensors shards are `mmap`-ed read-only without eagerly loading experts. Metal evaluates the router and fetches only missing `top_k` expert planes (`10 / 512` per layer = `1.95%`) into fixed-size Metal slabs managed by a segmented LRU (SLRU) policy. Across interactive coding/chat sessions, ~19-21 GiB of experts stay hot while >50% of the checkpoint stays on SSD.
2. **Overlapped Selected-Only Prefetch**: during prefill, each MoE layer dispatches a ~0.8 ms router pass, schedules multi-threaded reads for only missing experts, and overlaps that I/O with GPU attention and shared FFN execution.
3. **Optional On-Load Shared Weight Quantization (`--quant`)**: non-routed shared projections shrink from `4.31 GiB` (`native`) to `2.67 GiB` (`mxfp4`) while speeding up shared GEMV decode. Users prioritizing minimal KLD can keep `--quant native` (default) or `--quant int8-row`.
4. **FP16 KV Cache + Bounded Rolling Prefix Snapshots**: full-attention KV caches use FP16 (`--kv-cache fp16`), and prefix snapshots clone only fixed-size recurrent states (`~32 MiB`/snapshot).

**23.19 GiB Memory Breakdown (`--quant mxfp4 --expert-cache-mib 19456`):**

| Component | Resident Memory |
| --- | ---: |
| Shared weights (`MXFP4`) + native MTP/router layers | 2.27 GiB |
| Bounded SLRU MoE expert slab pool (hard cap) | 19.00 GiB |
| FP16 KV cache + GDP recurrent states + Metal arenas + runtime | 1.92 GiB |
| **Total Peak Physical Footprint** | **23.19 GiB** *(0 B swap)* |

```sh
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 \
  --expert-cache-mib 19456 \
  --max-model-len 131072 \
  --cc 4
```

---

## `llama.cpp` Comparison

Why `llama.cpp` (`2.89.0`, commit `b4db4eb`) is not directly timed in the tables above:
1. **Checkpoint format**: `llama.cpp` requires GGUF rather than MLX SafeTensors; the tested checkpoints above are MLX SafeTensors.
2. **Architecture coverage**: `llama.cpp` `b4db4eb` supports `qwen4exp` (GGUF only) and does not yet implement `mistral_large5`.
3. **Residency model**: `llama.cpp` relies on OS `mmap` / full-model residency rather than a bounded SLRU GPU expert slab pool with selective plane loading.

For GGUF checkpoints, [`benchmarks/compare.py`](benchmarks/compare.py) includes a `llama` subcommand that times `llama-server` over the same OpenAI SSE loop and measures `/usr/bin/time -l` peak physical footprint:

```sh
python3 benchmarks/compare.py llama \
  --llama-server /path/to/llama-server \
  --gguf /path/to/model.gguf
```

### Feature & Architecture Matrix

| Capability | `inferrax` | Apple MLX (`mlx-lm` / `omlx`) | `llama.cpp` (Metal) |
| --- | --- | --- | --- |
| Runtime language / deps | Rust + native Metal (no Python) | Python + C++ / Metal | C++ / Metal |
| Checkpoint format | MLX SafeTensors (read-only mmap, HF symlinks) | MLX SafeTensors | GGUF |
| Bounded selective MoE GPU cache | **Yes (SLRU slab pool + overlapped I/O)** | No (full model loaded) | No (mmap / OS paging) |
| Native VLM image input | **Yes (Qwen4 / Qwen3.5 float ViT + 3D MRoPE)** | Yes (`mlx-vlm`) | Yes (`mmproj`) |
| Metal 4.1 NAX `matmul2d` kernels | **Yes (12 formats + dynamic act quant)** | Partial (select formats) | No |
| On-load weight requantization | **Yes (`int8-row`, `mxfp8`, `nvfp4`, `mxfp4`, etc.)** | Offline conversion | Offline conversion |
| Built-in speculation | **DFlash2 (MXFP4) + native MTP** | Draft model / oMLX MTP | Draft model |
| Prefix cache | **Rolling multi-checkpoint + multimodal hashing** | Exact prefix KV cache | Slot prompt cache |
| OpenAI + Anthropic HTTP/SSE + HUD | **Built-in (`inferrax serve`)** | Separate servers (`omlx` / LM Studio) | Built-in `llama-server` |
