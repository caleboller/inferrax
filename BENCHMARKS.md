# inferrax Benchmarks

All numbers below were measured on Apple Silicon hardware using release builds (`cargo build --release --locked --offline`), greedy decoding, and macOS Mach physical memory footprint (`task_vm_info.phys_footprint` / `/usr/bin/time -l peak memory footprint`), with no Python or MLX runtime inside `inferrax`.

## Test Hardware & Software

- **Machine**: Apple M5 Max (40-core GPU, 18-core CPU, 64 GiB unified memory)
- **OS / GPU**: macOS 27.3, Metal 4.1 (NAX `tensor_ops::matmul2d` enabled)
- **inferrax**: **`v0.1.1`** (and `v0.1.0` baseline for version-to-version deltas), Rust + native Metal Shading Language + Objective-C bridge
- **`mlx-rs`**: [`OminiX-ai/OminiX-MLX`](https://github.com/OminiX-ai/OminiX-MLX) (`qwen4-mlx` / `qwen3-5-35b-mlx`, Rust `mlx-rs` v1.2.0, release build, SSD PLE offload)
- **Apple MLX**: `mlx 0.32.5`, `mlx-vlm 0.8.3`, `mlx-lm 0.32.3.dev9`, `omlx 0.8.8`
- **LM Studio**: LM Studio `0.4.31` (`Splash 1.8.0` backend for Qwen4-35B-A3B, `oMLX 0.12.0` backend for Inkling-2-Mini & Mistral 5 95B-A7B)
- **llama.cpp**: `2.89.0` (commit `b4db4eb`, Apple Metal + AdvSIMD) - see [llama.cpp comparison](#llamacpp-comparison)

Reproduce short-prompt sweeps with [`benchmarks/compare.py`](benchmarks/compare.py) and KLD sweeps with [`examples/quant_kld.rs`](examples/quant_kld.rs).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-dark.png">
    <img src="docs/bench-qwen4-light.png" alt="Qwen4-35B-A3B benchmark comparison across Inferrax v0.1.1 (INT8 KV and FP16 KV), LM Studio Splash, Inferrax v0.1.0, Apple MLX, and mlx-rs." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-caps-dark.png">
    <img src="docs/bench-qwen4-caps-light.png" alt="Qwen4-35B-A3B bounded 4 GB and 8 GB expert cap benchmark comparison showing Inferrax v0.1.1 hit/miss GPU-I/O overlap and 16K outer prefill slab vs v0.1.0." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-inkling2-dark.png">
    <img src="docs/bench-inkling2-light.png" alt="Inkling-2-Mini benchmark comparison across Inferrax v0.1.1 + DFlash2 (FP16 and INT8 KV), Inferrax + native DSpark, LM Studio oMLX 0.12.0, and Apple MLX mlx_vlm." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-mistral5-dark.png">
    <img src="docs/bench-mistral5-light.png" alt="Mistral 5 95B-A7B bounded residency benchmark comparison across Inferrax v0.1.1, Apple MLX, and LM Studio." width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/v011-engines-dark.png">
    <img src="docs/v011-engines-light.png" alt="Multi-engine benchmark comparison across inferrax v0.1.1, inferrax v0.1.0, mlx-rs (OminiX-MLX), Apple MLX 0.32.5, oMLX 0.8.8, and LM Studio across Qwen4-35B-A3B, Mistral 5 95B-A7B, and Qwen3.5-9B." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.gif">
    <img src="docs/speedup-light.gif" alt="Inferrax vs Apple MLX Animated Benchmark Comparison" width="740">
  </picture>
</p>

---

## Short-Prompt Decode Benchmarks (128 Output Tokens)

### Model 1: Qwen4-35B-A3B (4-bit MoE, 35B total / 3B active)

- **Checkpoint**: `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` (affine 4-bit group-64, BF16 scales/biases, 40 layers, hybrid GatedDeltaNet + GQA + hyperconnections + PLE)
- **Draft model (speculative rows)**: `RadixArk/Qwen4-35B-A3B-Dflash2`, quantized on-load to **MXFP4** (`135.9 MiB` weights), adaptive Dinkelbach depth sizing, bit-exact greedy parity verified against ordinary `inferrax`
- **Workload**: Short-prompt decode (41-token coding prompt and 54-token chat prompt, 128 output tokens each, warm weights with fresh KV/recurrent state per trial)

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Cold Boot | Peak Phys Footprint | vs Apple MLX (Coding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mlx-rs`** (`OminiX-MLX`, SSD PLE, greedy) | 77.1 tok/s | 259.9 ms | 76.7 tok/s | 225.1 ms | 2.3-3.1 s | 19.80 GiB | 0.95× |
| **Apple MLX** (`mlx 0.32.5`, greedy, full model) | 81.5 tok/s *(79.6-83.4)* | 55.4 ms | 84.9 tok/s *(83.3-86.5)* | 65.4 ms | ~4.5 s | 19.72 GiB | 1.00× |
| **inferrax** (ordinary greedy, bounded MoE cache) | **182.8 tok/s** *(178.3-182.8)* | 71.0-73.0 ms | **181.1 tok/s** *(177.9-181.1)* | 88.2-89.3 ms | **0.22 s** | **11.03-12.51 GiB** | **2.24× faster**, **37-44% less RAM** |
| **LM Studio** (`Splash 1.8.0` + DFlash2) | 258.4 tok/s *(242-286)* | - | - | - | 16.7-24.6 s | 22.52 GiB | 3.17× |
| **inferrax `v0.1.0` + DFlash2** (`mxfp4`, linear) | **274.9 tok/s** *(68.9% acc)* | 74.3 ms | **227.5 tok/s** *(63.5% acc)* | 92.7 ms | **0.22 s** | **12.51 GiB** | **3.37× faster**, **37% less RAM** |
| **inferrax `v0.1.1` + DFlash2** (`mxfp4`, tree, FP16 KV) | **264.0-288.0 tok/s** *(71.3% acc)* | 84.0 ms | 112.6-138.0 tok/s* | 109.0 ms | **0.22 s** | **12.98 GiB** | **up to 3.53× MLX / 3.74× mlx-rs** |
| **inferrax `v0.1.1` (`--kv-cache int8`, ordinary)** | **163.7 tok/s** | **68.7 ms** | **161.7 tok/s** | 105.7 ms | **0.22 s** | **19.0 GiB** | **2.01× MLX**, `0.020` KLD |
| **inferrax `v0.1.1` + DFlash2 (`--kv-cache int8`)** | **320.6 tok/s** | 92.0 ms | **176.7 tok/s** | 114.9 ms | **0.22 s** | **19.0 GiB** | **3.93× MLX / 1.24× LM Studio** |

*\*Note: `v0.1.1` FP16 short-prompt runs and `mlx-rs` runs were captured while desktop video encoding used ~30% background GPU; `v0.1.1` coding still reached `288.0 tok/s` peak (`264.0` median) at `12.98 GiB` peak footprint and `0 B` swap. `--kv-cache int8` runs use warm 19 GiB expert cache (`0 B` swap).*

### Model 2: Inkling-2-Mini (Looped 48-Visit MoE, Mixed NVFP4 + MXFP8 + DFlash2 Tree & Native DSpark)

- **Checkpoint**: `lmstudio-community/Inkling-2-Mini-MLX-4bit` (`17.27 GiB` on disk, 24 physical layers unrolled into 48 visits via 3-pass looped core `6..17`, mixed NVFP4 `weight_scale_2` layers `0..19` + MXFP8 layers `20..23`, sliding-window + global banded-relative-bias attention with sinks & sigmoid gates, static/dynamic k=4 short convs, Block AttentionResidual, loop MessageControllers)
- **Branching-tree DFlash2 & native 8-token DSpark (`src/dflash2.rs`, `src/dspark.rs`)**:
  - **DFlash2** (`incoai/Inkling-2-Mini-DFlash2`, `--draft-format mxfp8`, `9.8–9.9 s` load): 15-node branching speculative tree verified in a single Metal 4.1 command buffer with deferred GPU conv/KV compaction (`ops_conv_hist_restore_batch` + `ops_tree_accept_kv_batch`) and **100% bit-exact greedy parity** across all 6 short & long prompts (`0.000e0` across 40/40 attention tree/serial cases)
  - **DSpark / MTP** (`mtp.safetensors`, `606 MiB`, `0.43 s` cold boot): standalone zero-sync GPU Markov RNN drafter with **100% bit-exact greedy parity** on both Metal 4.1 and Metal 3.2
- **Modular Metal 4.1 ops (`src/ops.rs`, `native/ops.{metal,inc}`)**: native Metal 4.1 `MTL4` concurrent auto-hazard tape, 8 KB SRAM hybrid `16×32` Affine4 NAX multi-projection, 4-tier 16-lane coalesced register-resident small-batch MoE (`s2/s4/s8/s16`, NVFP4 & MXFP8), Metal 4.1 NAX16 FP32 Affine4 MoE, direct-device `ops_attn_split_nax` (FP16 & INT8 KV) + `ops_attn_flash_nax_hd128_{fp16,int8}` prefill, and zero-SRAM-bloat `ops_attn_residual_fast`
- **Cross-engine fidelity vs Apple MLX (`mlx_vlm 0.8.3`, 64 full-vocab 200,058-token steps)**: FP16 KV Mean KLD = **`0.00235`** (**`100.0%` Top-1**, `100.0%` Top-5, PPL `9.836` vs `9.850`); INT8 KV Mean KLD = **`0.00548`** (**`100.0%` Top-1**, `100.0%` Top-5, PPL `9.944`)

| Engine & Mode | Short Code (128 / 512 tok) | Short Think / Chat (128 tok) | 4K Decode (TTFT) | 16K Decode (TTFT) | Peak Phys (Short / 4K / 16K) | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple MLX** (`mlx_vlm 0.8.3`, full load) | 43.5 tok/s / — | — / 43.3 tok/s | 40.6 tok/s (3.39 s) | 39.1 tok/s (11.51 s) | 17.0 / 23.0 / **46.0 GiB** | 0.0 MiB |
| **LM Studio** (`oMLX 0.12.0`, `15.41 s` load) | 57.8 tok/s / — | 57.8 / 48.0 tok/s | 46.2 tok/s (9.11 s) | 52.1 tok/s (21.16 s) | 17.0 / 18.0 / 19.0 GiB | 0.0 MiB |
| **inferrax `v0.1.1`** (ordinary, FP16 KV, 16 GiB cap) | 75.2 / 73.6 tok/s | 74.2 / 74.3 tok/s | 73.2 tok/s (**1.23 s**) | 67.8 tok/s (**5.12 s**) | **16.0 / 17.0 / 17.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1` + DSpark** (`FP16 KV`, `0.43 s` load) | **144.7 / 148.1 tok/s** *(3.3× MLX)* | 124.0 / 85.9 tok/s | 124.2 tok/s (**1.30 s**) | 118.4 tok/s (**5.55 s**) | **16.0 / 17.0 / 18.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1` + DFlash2** (`INT8 KV`, `9.75 s` load) | **186.8 / 116.0 tok/s** *(4.3× MLX)* | **157.1 / 91.3 tok/s** | **136.8 tok/s** (**2.01 s**) | **112.7 tok/s** (**7.50 s**) | **17.0 / 18.0 / 18.0 GiB** *(2.56× less RAM)* | **0.0 MiB** |
| **inferrax `v0.1.1` + DFlash2** (`FP16 KV`, `9.88 s` load) | **207.0 / 153.1 tok/s** *(4.76× MLX / 3.58× LMS)* | **171.9 / 110.3 tok/s** | **168.4 tok/s** (**1.26 s**, *7.2× LMS*) | **150.0 tok/s** (**5.27 s**, *4.0× LMS*) | **17.0 / 18.0 / 19.0 GiB** | **0.0 MiB** |
| **inferrax `v0.1.1`** (ordinary, INT8 KV, **8 GiB cap**) | 24.4 tok/s / — | — / 25.5 tok/s | 24.6 tok/s (11.4 s) | — | **9.4 / 10.0 GiB** *(fits 16 GB Mac)* | **0.0 MiB** |

*(100% needle recall `COBALT-8821-DELTA` and **30/30 100% bit-exact greedy parity** across ordinary, DSpark, and DFlash2 on both FP16 and INT8 KV across all 6 workloads. Measured on Apple M5 Max 64 GB.)*

### Model 3: Mistral 5 95B-A7B (MoE + MTP, 95B total / 7B active)

- **Checkpoint**: Mistral Large 5 architecture (`mistral_large5`, 40 layers, 512 routed experts/layer, 10 active/token, hybrid multi-step GDP + sparse-indexer MQA + 3-stream wide residual + native MTP head), **46.55 GiB on disk** (`1,753` tensors)
- **Workload**: Short-prompt Python Dijkstra coding prompt (`max_tokens=128`, greedy decoding, OpenAI SSE streaming via `inferrax serve` vs direct `omlx` / `mlx 0.32.5` generation)

| Engine & Memory Profile | Warm Decode | Warm TTFT | Cold TTFT / Load | MTP Acc | Peak Phys Footprint | macOS Swap Delta | Fits 32-36 GiB Mac? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`mlx-rs`** (`OminiX-MLX`) | *(unsupported)* | - | - | - | - | - | No (`mistral_large5` N/A) |
| **LM Studio** (`oMLX 0.12.0`) | *(refused @ 55%)* | - | - | - | *(48.88 GB > 37.02 GB cap)* | - | **No** |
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
    <img src="docs/long-context-light.png" alt="Long-context 4K to 120K prefill, decode, and peak memory comparison across inferrax v0.1.1, inferrax v0.1.0, LM Studio (Splash 1.8.0 / oMLX 0.12.0), Apple MLX, and mlx-rs on Qwen4-35B-A3B and Mistral 5 95B-A7B." width="900">
  </picture>
</p>

All long-context runs disable prefix caching (`--prefix-cache-entries 0` on `inferrax`, unique per-length prompt salts on LM Studio with `cached_tokens=0` verified, `temperature=0.0`, 64 generated tokens) so every point measures a full fresh prefill and decode pass.

### Qwen4-35B-A3B (Sparse QSA) vs `v0.1.0`, LM Studio Splash, Apple MLX & `mlx-rs` (`4K` to `120K`)

- **`inferrax v0.1.1`** (Metal 4.1 WY-NAX DeltaNet + Sparse QSA + Metal 4 residency fix + DFlash2 tree): loads in `0.22 s`, warm `--expert-cache-mib 20480`, `0 B` swap across all points (`4K` to `120K`), 100% needle recall (`COBALT-8821-DELTA`).
- **LM Studio** (`splash 1.8.0`, default load `-c 131072`): loads in `16.7-24.6 s` at `22.52-23.49 GiB` Mach `phys_footprint` with built-in DFlash2 speculation enabled.
- **Apple MLX** (`mlx-vlm 0.8.3` / `mlx 0.32.5`): external PLE loader (`cache_rows=0`), `mx.set_cache_limit(256 << 20)`, 2048-token prefill chunks.
- **`mlx-rs`** (`OminiX-MLX/qwen4-mlx`, SSD PLE offload): loads in `2.29-2.51 s`; single-pass prefill spikes to `43.86 GiB` (`+6.58 GiB` swap) at `15,168` tokens (stopped before 32K to avoid OOM).

| Prompt Tokens | `mlx-rs` `pp` / `tg` (`phys`) | Apple MLX `pp` / `tg` | `inferrax v0.1.0` + DF2 `pp` / `tg` | **`inferrax v0.1.1` + DF2 `pp` (TTFT) / `tg` (`peak`)** | LM Studio Splash `pp` (TTFT) / `tg` (`phys`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,713 | 1,128 / 51.4 (23.94G) | 1,364 / 56.8 | 3,428 / 112.8 | **4,918** (0.76 s) / **215.8** *(3.8× MLX)* (20.33G) | 4,979 (0.75 s) / 262.0 (22.52G) |
| 15,167 | 698 / 15.0 (43.86G, +6.6G sw) | 1,935 / 44.6 | 3,389 / 138.3 | **4,777** (3.18 s) / **161.5** *(1.10× LMS pp)* (21.30G) | 4,350 (3.49 s) / 178.8 |
| 30,496 | *(stopped: swap)* | 1,985 / 53.9 | 3,275 / 110.3 | **4,646** (6.56 s) / **214.7** *(1.10× LMS pp, 4.0× MLX)* (21.66G) | 4,231 (7.21 s) / 223.5 |
| 61,346 | *(stopped: swap)* | 1,550 / 20.1 | 3,154 / 146.6 | **4,430** (13.85 s) / **175.6** *(1.23× LMS pp, 8.7× MLX)* (23.17G) | 3,588 (17.11 s) / 212.3 (23.49G) |
| 113,244 | *(stopped: swap)* | *(not run)* | 2,766 / 97.9 *(ord)* | **4,139** (27.36 s) / **196.3** *(1.21× LMS pp, 2.0× v0.1.0)* (25.68G) | 3,422 (33.10 s) / 237.6 |

**Qwen4-35B-A3B with `--kv-cache int8`** (1.97× smaller packed INT8 KV cache, full NAX QSA prefill + INT8 NAX Split-K decode, Mean KLD = `0.02023`, `95.3%` Top-1, `100.0%` Top-5, **100% needle recall 4K–113K**, `0 B` swap):

| Prompt Tokens | Ordinary `--kv-cache int8` `pp` (TTFT) / `tg` (`peak`) | DFlash2 + `--kv-cache int8` `pp` (TTFT) / `tg` (`peak`) | Needle |
| ---: | ---: | ---: | :---: |
| 3,713 | 3,157 (1.18 s) / 138.7 *(20.0 GiB)* | **3,845** (0.97 s) / **200.6** *(20.0 GiB)* | Pass |
| 15,167 | 3,766 (4.03 s) / 150.3 *(21.0 GiB)* | **4,332** (3.50 s) / **185.9** *(21.0 GiB)* | Pass |
| 30,496 | 3,813 (8.00 s) / 153.1 *(22.0 GiB)* | **4,207** (7.25 s) / **231.5** *(22.0 GiB)* | Pass |
| 61,346 | **5,771** (**10.63 s**) / 145.8 *(23.0 GiB)* | 3,850 (15.93 s) / **192.8** *(22.0 GiB)* | Pass |
| 113,244 | **5,014** (**22.58 s**) / 130.8 *(25.0 GiB)* | 3,539 (32.00 s) / **212.6** *(24.0 GiB)* | Pass |

### Qwen4-35B-A3B Tight Bounded Expert Caps (`4 GB` & `8 GB`, Single Stream, Ordinary Greedy)

Measured across 2 rounds of 8 short 200-token prompts + a 9,813-token long prompt (`--kv-cache int8 --prefix-cache-entries 0`, `0.0 MiB` swap, no draft head). `v0.1.1` combines active-layer `ExpertCache` pinning, decode hit/miss GPU-I/O overlap, a single-pass `16384` outer prefill slab for tight caps, and 64-expert pipelined prefill micro-groups:

| Expert Cap | Short Decode Median (2 Rounds) | Short Peak Prompt | 9.8K Prompt TTFT (`pp`) | Peak Phys Footprint | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4 GB** (`--expert-cache-mib 4096`) | **31.0–32.1 tok/s** | 34.5 tok/s | **2.50 s** (`3,928 tok/s`) | **8.00–8.56 GiB** | **0.0 MiB** |
| **8 GB** (`--expert-cache-mib 8192`) | **46.8–49.1 tok/s** | 53.8 tok/s | **2.47–2.92 s** (`3,981 tok/s`) | **12.00–13.00 GiB** | **0.0 MiB** |

*(Checkpoints that include native 4-stream HC `mtp.*` weights automatically enable `inferrax`'s built-in Qwen4 MTP drafter; `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` ships without `mtp.*` tensors.)*

### Concurrent 4×16K Shared-Prefix Serving (`--cc 4 --prefix-cache-entries 4`, Issue #15)

In `v0.1.0`, simultaneous requests sharing a long prefix serialized and re-prefilled the entire prefix (and popping the sole cache entry for request 1 forced peers 2-4 to miss). `v0.1.1` adds single-CB GPU blit state cloning (`emlx_clone_buffers_raw`) for warm concurrent sharing and leader/peer coalescing for cold bursts:

| Version & Wave (4 simultaneous ~15.2K shared-prefix requests, 64 out each) | Mean TTFT | Max TTFT | Total Wall | Aggregate Decode | Warm Prefix Hits | Peak Phys | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inferrax v0.1.0` (Issue #15 baseline, ~20.9K shared prefix) | 78,780 ms | - | - | 7.0 tok/s | 1 / 4 | 29.01 GiB | - |
| **`inferrax v0.1.1` Cold Wave** (cold prefix coalescing + GPU blit-clones) | **7,882 ms** *(10× faster)* | 9,107 ms | 11.28 s | **22.7 tok/s** | coalesced | 23.45 GiB | **0.0 MiB** |
| **`inferrax v0.1.1` Warm Wave** (all 4 simultaneous peers clone warm GPU prefix) | **307 ms** *(256× faster)* | **371 ms** | **2.26 s** | **110.6 tok/s** *(15.8×)* | **4 / 4** (`15,139` tok) | 25.36 GiB | **0.0 MiB** |

### Mistral 5 95B-A7B (`4K` to `120K`, DSA Sparse Attention + MTP, 19 GiB Cap)

Measured with `--quant mxfp4 --expert-cache-mib 19456 --max-model-len 131072 --lookahead 4` (`3.58 s` cold boot, `0 B` macOS swap added across every length). On the exact same 64 GiB M5 Max, **LM Studio (`omlx 0.12.0`) refused to load this checkpoint at 55%** (`48.88 GB` exceeds the `37.02 GB` dynamic memory ceiling) and **`mlx-rs` (`OminiX-MLX`) does not implement `mistral_large5`**.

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
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-summary-dark.png">
    <img src="docs/kld-summary-light.png" alt="Full-vocabulary KL divergence Pareto curve, Qwen3.5-9B BF16 metrics, Qwen4-35B-A3B 8-bit MoE KLD, and Cross-Engine Fidelity vs Apple MLX." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-dark.gif">
    <img src="docs/kld-light.gif" alt="Animated full-vocabulary KL divergence, top-5/top-1 agreement, and warm decode throughput across --quant formats against Apple MLX BF16 on Qwen3.5-9B-MLX-bf16." width="800">
  </picture>
</p>

All KLD tables below are measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 261 next-token full-vocabulary probability distributions (`log_softmax` in `f64`). By default, routers/gates, hyperconnection mixers, PLE, QSA indexers, `.mtp.` layers, routed experts, and `lm_head` (under 4-bit formats) remain at native checkpoint precision.

### 1. True Unquantized BF16 Reference (`mlx-community/Qwen3.5-9B-MLX-bf16`)

Reference distribution $P$ = **Apple MLX (`mlx 0.32.5`) BF16** step-by-step logits on the exact same unquantized BF16 checkpoint (`PPL = 8.943`, `26.2 tok/s`). Warm decode throughput measured via `inferrax serve` (128 output tokens, greedy). (`mlx-rs` `qwen3-5-35b-mlx` rejects unquantized BF16 checkpoints.)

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

Reference distribution $P$ = **`lmstudio-community/Qwen4-35B-A3B-MLX-8bit`** unmodified (`native`, `PPL = 5.693`, `expert_cache = 20480 MiB`). The final row evaluates the separate offline 4-bit checkpoint (`lmstudio-community/Qwen4-35B-A3B-MLX-4bit`, where routed experts, PLE, and attention are all 4-bit) against the same 8-bit reference logits.

| Checkpoint & Format (`--quant`) | Shared RAM | Mean KLD | p95 KLD | Max KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-MLX-8bit` `native` *(ref)* | 2.30 GiB | `0.00000` | `0.00000` | `0.00000` | 100.0% / 100.0% | 5.693 |
| `Qwen4-35B-A3B-MLX-8bit` `int8-row` | 2.20 GiB | `0.04691` | `0.13932` | `2.81578` | 93.1% / 99.6% | 5.740 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp8` | 2.25 GiB | `0.05308` | `0.11204` | `4.05190` | 93.1% / 99.2% | 5.836 |
| `Qwen4-35B-A3B-MLX-8bit` `nvfp4` *(native `lm_head`)* | 1.71 GiB | `0.09119` | `0.31764` | `4.30744` | 85.4% / 98.9% | 5.916 |
| `Qwen4-35B-A3B-MLX-8bit` `mxfp4` *(native `lm_head`)* | 1.67 GiB | `0.11194` | `0.42982` | `1.24913` | 85.4% / 98.5% | 5.971 |
| `Qwen4-35B-A3B-MLX-8bit` `int4-row` *(native `lm_head`)* | 1.64 GiB | `0.49209` | `1.98311` | `4.26021` | 75.1% / 92.7% | 7.787 |
| `Qwen4-35B-A3B-MLX-4bit` `native` *(offline 4-bit ckpt)* | 1.24 GiB | `0.65684` | `2.82442` | `8.12706` | 73.2% / 93.5% | 8.985 |

### 3. Cross-Engine Fidelity on 4-bit Qwen4 (`lmstudio-community/Qwen4-35B-A3B-MLX-4bit` vs Apple MLX)

Both engines load the exact same `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` checkpoint on disk. Here "Apple MLX FP32" and "Apple MLX BF16" refer to Apple MLX's compute/activation dtype when running that 4-bit checkpoint (not an unquantized BF16 model).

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

| Capability | `inferrax` | `mlx-rs` (`OminiX-MLX`) | Apple MLX (`mlx-lm` / `omlx`) | `llama.cpp` (Metal) |
| --- | --- | --- | --- | --- |
| Runtime language / deps | Rust + native Metal (no Python/MLX) | Rust bindings over `mlx-c` / Metal | Python + C++ / Metal | C++ / Metal |
| Checkpoint format | MLX SafeTensors + pre-packed `.rax` + direct HF Hub pull/push | MLX SafeTensors | MLX SafeTensors | GGUF |
| Bounded selective MoE GPU cache | **Yes (SLRU slab pool + overlapped I/O)** | SSD PLE offload only (full experts in RAM) | No (full model loaded) | No (mmap / OS paging) |
| Mistral 5 (`mistral_large5`) | **Yes (bounded routed experts + DSA + MTP)** | No | Yes (`omlx`, full load) | No |
| Native VLM image input | **Yes (Qwen4 / Qwen3.5 float ViT + 3D MRoPE)** | Yes (`qwen4-vision`) | Yes (`mlx-vlm`) | Yes (`mmproj`) |
| Metal 4.1 NAX `matmul2d` kernels | **Yes (12 formats + Apple10 native probe)** | Via prebuilt MLX metallib | Partial (select formats) | No |
| On-load weight requantization | **Yes (`int8-row`, `mxfp8`, `nvfp4`, `mxfp4`, etc.)** | Offline conversion | Offline conversion | Offline conversion |
| Built-in speculation | **DFlash2 (MXFP4 tree) + native DSpark/MTP** | Qwen4 1-layer MTP | Draft model / oMLX MTP | Draft model |
| Concurrent prefix sharing | **GPU blit-clone + cold coalescing + multimodal hash** | Single-stream CLI example | Exact prefix KV cache | Slot prompt cache |
| APIs, HUD & agent launchers | **OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic + HUD + `launch` (`xerxes`, `hermes`, `claude`, `codex`, `opencode`)** | Separate apps | Separate servers (`omlx` / LM Studio) | Built-in `llama-server` |
