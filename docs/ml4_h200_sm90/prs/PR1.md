<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: main (a9e4548768) | Head branch: pr1-sm90-xdec-moe -->
<!-- Title: [Perf] [NVIDIA] moe: Add SM90 NVFP4 W4A16 persistent XDEC MoE backend for E_local <= 160 -->

## Motivation

On `8× NVIDIA H200` (`SM90`, `TP8`), serving `mistralai/Mistral-Large-4-1T-A52B-NVFP4` (`71` MoE layers, `E=128` routed experts, `top_k=4`, `H=6144`, `I_local=768`) falls back to `--moe-runner-backend marlin`, which executes each NVFP4 MoE layer as multiple separate W4A16 launches plus a standalone shared-expert residual add. On Stock `C=32` prefill traces on `8× H200` `TP8`, Marlin NVFP4 MoE accounted for **~37–39% of GPU step time** (`36.8–36.9%` in `MoE_Marlin_Routed`, `~39.1%` including reduce/align/act).

A checkpoint scan across all `27,264` routed NVFP4 expert weight-scale matrices (`71 × 128 × 3`) confirmed:
- Global non-zero E4M3 scale range: `[3.25, 448.0]` (`0` subnormals `< 2^-6`, `0` values outside `[2.0, 448.0]`).
- Max per-matrix `max/min` ratio: `137.85` (`0` matrices `> 224`), `0` `w1`/`w3` global-scale mismatches.

Every routed expert weight matrix in `Mistral-Large-4-1T-A52B-NVFP4` fits a 6-bit E4M3 scale representation with exact re-encoding at weight-load time, enabling a persistent Hopper (`sm_90a`) W4A16 kernel that fuses gate/up, SiLU-and-mul, and down projections (plus optional shared-expert residual accumulation) while keeping **BF16 activations and FP32 accumulation** identical in precision to stock Marlin.

## Modifications

This is **PR 1 of 5** in our cumulative `8× H200` (`SM90`) `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark` optimization stack (branch `pr1-sm90-xdec-moe`, base `a9e4548768`; `13 files, +5,797/-0`).

- **SM90 NVFP4 W4A16 persistent XDEC kernel (`python/sglang/kernels/kda_kernels/sm90_nvfp4_w4a16_moe/`, `python/sglang/kernels/kda_kernels/sm90_nvfp4_w4a16_moe/include/flashinfer/fused_moe/sm90_nvfp4_w4a16/`):**
  - Added SM90 (`sm_90a`) W4A16 persistent decode (`decode.cuh`, `sm90_nvfp4_w4a16_moe_decode.cu`) and prefill (`prefill.cuh`, `sm90_nvfp4_w4a16_moe_prefill.cu`) kernels widened to `E_local <= 160` in warp-32 groups (`kExpGroups=5` for `E_local <= 160`, `4` for `E=128`).
  - Included `NT=4` decode tiling and fused shared-expert residual add (`prefill.cuh`, `decode.cuh`) to eliminate a separate residual addition launch on the MoE output.
  - Included upstream FlashInfer `NOTICE` attributing the Hopper W4A16 MoE lineage (`flashinfer#9837` baseline).
- **ModelOpt FP4 integration & load-time repacking (`python/sglang/srt/layers/quantization/modelopt_quant.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/kernels/ops/moe/__init__.py`):**
  - Repacks NVFP4 weights and E4M3 block scales once during `process_weights_after_loading`, verifying scale representability at load time and falling back to stock Marlin whenever any hardware, dtype, or shape precondition is unmet.
  - Wired optional shared-expert output accumulation into the MoE return path in `deepseek_v2.py` when the SM90 XDEC path is active.
- **Kill switches & gates (`python/sglang/srt/environ.py`):**

| Env Var | Default | Restore Stock | Scope |
|---|---|---|---|
| `SGLANG_ENABLE_SM90_XDEC_MOE` | `True` (SM90 auto-gated) | `0` | Restores stock Marlin; off in deterministic mode |
| `SGLANG_SM90_XDEC_PREFILL_MIN_TOKENS` | `0` (shape-auto) | `0` | Overrides decode→prefill switchover token count |

### Upstream Architecture & Reproducibility Note
- **Upstream split:** For upstream submission, the SM90 NVFP4 W4A16 XDEC kernel changes live in our companion FlashInfer draft PR ([`PierreNowak/flashinfer-sm90-nvfp4-moe#1`](https://github.com/PierreNowak/flashinfer-sm90-nvfp4-moe/pull/1), stacked on [`flashinfer-ai/flashinfer#9837`](https://github.com/flashinfer-ai/flashinfer/pull/9837)), paired with thin SGLang draft PR [`#6`](https://github.com/PierreNowak/sglang-mistral-large-4-h200/pull/6) (`+377` production LOC, zero vendored CUDA). Both `PR #6` and FlashInfer `PR #1` are **CPU-tested drafts (`7/7` + `49/49` CPU unit tests & AST signature parity)** and have **not yet been compiled or run live on GPU**.
- **Why vendored here:** The kernel files are temporarily vendored in `pr1-sm90-xdec-moe` solely for self-contained, single-repo reproducibility without compiling a custom FlashInfer wheel first; all `1× H200` and `8× H200` GPU numbers were measured on this vendored PR.

### Generality and Limits
- **Hardware:** NVIDIA Hopper (`SM90`, `sm_90a`) only. Non-SM90 GPUs (Blackwell SM100, Ampere SM80, ROCm/HIP) skip the gate and execute stock Marlin unchanged.
- **Shapes & Checkpoints:** Requires `modelopt_fp4` NVFP4 routed expert weights with `E_local <= 160`, BF16 activations, and E4M3 scales within representable bounds; unlisted shapes or out-of-range scales fall back to stock Marlin.
- **Precision & Determinism:** Keeps BF16 activations and FP32 accumulation (identical input/weight/accumulator precision to Marlin). Outputs can differ from Marlin only in floating-point summation order across split-K/CTA reductions; therefore disabled under `--enable-deterministic-inference`.

## Accuracy Tests

- **1× H200 Kernel Verification:** Standalone `1× H200` parity scripts verified XDEC decode and prefill kernels against FP32 / Marlin references across ML4 shapes (`H=6144, I_local=768, E=128, top_k=4`, `M=1..8192`), including fused shared-expert residual add and CUDA Graph capture replay: **PASS**.
- **End-to-End Stack Verification (`+PR1..+PR5`):**
  - `llm-parity-kl --require-decode-tf` with BF16 prefill attention (`--dsa-prefill-backend flashmla_sparse`, Text `LongBench-v2` 16p + Multimodal `prompts-mm` 8p vs stock `a9e4548768` noise floor): **BOTH GATES `PASS` (`0` failures)** — Text decode-TF JSD `0.02186` vs `0.02201` floor (`top1_diff 8.50%` vs `9.47%`); MM decode-TF JSD `0.00161` vs `0.00169` floor (`top1_diff 2.93%` vs `3.12%`).
  - `sgl-eval gsm8k` (`n=1319`, `T=1.0, top_p=0.95, reasoning_effort=low, seed=1, num_threads=64`, measured on `+PR5` default `flashmla_sparse_q8`): `+PR5` **`96.06%`** (`0%` error) vs Stock **`96.59%`** (`0%` error; `z = -0.72`).
  - `T=1.0` DSpark rejection-sampling exactness (`n=128`, measured on `+PR5` default `flashmla_sparse_q8`): **`PASS`** (`passed_vs_ref=true`, `mean_tvd_t0=0.0`, `mean_tvd_decode_t1=0.0468`, `min_exact_binom_p=0.0809`).

## Speed Tests and Profiling

- **Hardware:** `8× NVIDIA H200 SXM` (`SM90`, 141 GB HBM3e/GPU, NVLink-4)
- **Model:** `mistralai/Mistral-Large-4-1T-A52B-NVFP4` (with bundled `DSpark` draft)
- **Base:** `main` (`a9e4548768`) | **Head:** `pr1-sm90-xdec-moe` (`+PR1`)
- **Launch command (identical flags on Stock and PR 1, zero extra env vars):**
  ```bash
  python3 -m sglang.launch_server \
    --model-path /mnt/ml4/models/Mistral-Large-4-1T-A52B-NVFP4 \
    --tp-size 8 --mem-fraction-static 0.85 \
    --speculative-algorithm DSPARK --max-running-requests 64 \
    --reasoning-parser auto --tool-call-parser auto \
    --enable-metrics --enable-cache-report
  ```
- **Benchmark command (`sglang.benchmark.serving`, `ISL=1024, OSL=512`, `num_prompts=max(64, 2*C)`, `--flush-cache`, 1 pass per rung):**
  ```bash
  python3 -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --model /mnt/ml4/models/Mistral-Large-4-1T-A52B-NVFP4 \
    --dataset-name random --random-input-len 1024 --random-output-len 512 \
    --random-range-ratio 1.0 --num-prompts <max(64,2*C)> --max-concurrency <C> \
    --seed 42 --warmup-requests 0 --flush-cache --cache-report
  ```

### Isolated PR 1 Speedup (`Stock` → `+PR1`)

Throughput in `out tok/s/GPU`; TTFT and TPOT are medians (`Stock → +PR1`).

| C (n) | Stock | +PR1 | Gain | TTFT (S → +PR1) | TPOT (S → +PR1) |
|---|---:|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | **`31.18`** | **`1.119×`** | `127.1 → 93.5 ms` | `4.06 → 3.66 ms` |
| `C=8` (`64`) | `106.43` | **`135.94`** | **`1.277×`** | `163.5 → 118.8 ms` | `8.46 → 6.63 ms` |
| `C=16` (`64`) | `153.44` | **`205.66`** | **`1.340×`** | `672.1 → 494.4 ms` | `10.64 → 8.02 ms` |
| `C=32` (`64`) | `222.49` | **`286.43`** | **`1.287×`** | `1,814.1 → 1,225.0 ms` | `13.10 → 9.70 ms` |
| `C=48` (`96`) | `194.75` | **`246.54`** | **`1.266×`** | `1,960.2 → 1,568.5 ms` | `24.66 → 19.57 ms` |
| `C=64` (`128`) | `224.25` | **`283.31`** | **`1.263×`** | `3,016.9 → 1,925.5 ms` | `26.03 → 21.43 ms` |
| **Geomean** | **`128.11`** | **`161.03`** | **`1.257×`** | — | — |

DSpark mean accept length remained unchanged across all concurrencies (`3.78–3.84` Stock vs `3.78–3.82` `+PR1`).

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit) (`ruff` checked on touched Python files).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests) (kernel parity verified via standalone `1× H200` scripts against FP32/Marlin references; registered deterministic guard unit suite lands in PR 5).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations) (full stack guide & launch recipe consolidated in showcase branch `ml4-h200-sm90-all-prs`).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
