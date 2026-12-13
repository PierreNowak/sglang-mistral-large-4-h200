<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: pr2-sm90-dsa-attention-indexer | Head branch: pr3-sm90-comm-norm-fp8-fusion -->
<!-- Title: [Perf] [NVIDIA] distributed: Add SM90 NVLS pull/push AR+AddRMSNorm+FP8 fusion, CARv2 mc_out, and fused norm/quant -->

## Motivation

On `8× H200` (`TP8`), every `Mistral-Large-4` layer runs two `TP8` all-reduces (`o_proj` and `MoE/MLP`) immediately followed by `AddRMSNorm` and per-token-group FP8 activation quantization (`128`-element block scales for downstream `FP8_PB_WO` GEMMs). In Stock `C=32` chunked-prefill traces, the unfused `AllReduce → AddRMSNorm → FP8 quant` sequence accounted for **~13.2% of Stock `C=32` prefill GPU time** (and a larger share after MoE and attention speedups), paying redundant HBM round-trips for the full `[M, 6144]` BF16 hidden state between every launch.

In addition, `CustomAllReduceV2` previously required a pre-AllReduce D2D staging copy into the pull buffer; `CustomAllReduceV2.mc_out` returns a view directly into `pull_buffers[rank]` so upstream producers (`o_proj`, `down_proj`, XDEC MoE) write straight into the pull workspace, eliminating that pre-AllReduce copy, while prefill/decode `q_input_layernorm` + FP8 group quantization previously launched separate Triton/CUDA kernels.

## Modifications

This is **PR 3 of 5** in our cumulative `8× H200` (`SM90`) optimization stack (branch `pr3-sm90-comm-norm-fp8-fusion`, stacked on PR 2; `29 files, +4,283/-57`).

- **SM90 NVLS Pull & Push Fused `AllReduce + AddRMSNorm + FP8 Group Quant` (`python/sglang/kernels/jit/csrc/distributed/fused_all_reduce/{pull,push}/`, `python/sglang/kernels/jit/include/sgl_kernel/distributed/{pull,push}/epilogue/`, `python/sglang/kernels/ops/communication/fused_all_reduce/{pull,push}.py`, `python/sglang/srt/layers/communication/ml4_pull_ar_fusion.py`):**
  - Added pull-mode `add_rmsnorm_fp8.cuh` and push-mode `residual_rms_norm.cuh` epilogues that fuse the `TP8` NVLS multicast reduction, residual add, RMSNorm, and `128`-element FP8 E4M3 group quantization in a single kernel launch.
  - Added `CustomAllReduceV2` `mc_out` support and configurable multicast CTA count (`SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS`, `custom_all_reduce.cuh`, `custom_all_reduce_v2.py`, `parallel_state.py`, `engine.py`).
- **Standalone Fused `AddRMSNorm + FP8 Group Quant` & `RMSNorm + FP8 Group Quant` (`python/sglang/kernels/jit/csrc/elementwise/{add_,}rmsnorm_fp8_group_quant.cuh`, `python/sglang/kernels/ops/layernorm/fast_bf16_*.py`, `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/layers/quantization/fp8.py`):**
  - Added JIT-compiled out-of-place BF16 `AddRMSNorm`, `RMSNorm + FP8 quant`, and `AddRMSNorm + FP8 quant` kernels for layers and indexer inputs (`dsa_indexer.py`) that already consume `FP8_PB_WO` activations in stock SGLang.
- **Model Wiring (`mistral_large_4.py`, `deepseek_v2.py`, `deepseek_common/utils.py`, `forward_mla.py`, `forward_mha.py`, `ar_fusion.py`, `custom_all_reduce_fusion.py`):**
  - Wired fused AR+AddRMSNorm+FP8 quant and fused norm+FP8 quant into the `Mistral-Large-4` / `DeepSeekV2` attention and MoE boundaries, gated on SM90 and falling back to stock unfused ops whenever disabled or unsupported.
- **Kill switches (`python/sglang/srt/environ.py`):**

| Env Var | Default | Restore Stock | Scope |
|---|---|---|---|
| `SGLANG_ENABLE_SM90_COMM_NORM_FUSION` | `True` (SM90 TP) | `0` | Disables AR+norm+FP8 fusion, CARv2 `mc_out`, fused norm+FP8 |
| `SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS` | `0` (tuned) | `0` | Optional override for CARv2 multicast CTA count (`32` in PR 5) |

### Generality and Limits
- **Hardware:** SM90 (`sm_90a`) with single-node NVLink / NVLS (`TP > 1`) for the fused AR epilogues; standalone fused `AddRMSNorm + FP8 quant` works on SM90 for any `H` divisible by `128`.
- **Precision:** Only fuses FP8 group quantization into layers whose downstream GEMMs already quantize inputs to FP8 E4M3 (`128`-element groups) in stock SGLang. RMSNorm variance reduction remains FP32; differences from stock are limited to cross-rank floating-point summation order in NVLS reduction.

## Accuracy Tests

- **Kernel Verification (standalone `1×` / `8× H200` scripts):** Verified pull/push fused `AllReduce + AddRMSNorm + FP8 quant`, `CARv2 mc_out`, and standalone fused `AddRMSNorm + FP8` / `RMSNorm + FP8` kernels against PyTorch FP32 references across `M=1..8192`, `H=6144` (`1×` and `8× H200` `TP8`): **PASS**.
- **End-to-End Numerics (`+PR1..+PR5` with `--dsa-prefill-backend flashmla_sparse`):**
  - `llm-parity-kl --require-decode-tf` (Text `LongBench-v2` 16p + MM `prompts-mm` 8p): **BOTH GATES `PASS` (`0` failures)** — confirming all PR 3 fused AR/norm/FP8 paths match stock within the stock-vs-stock noise floor.

## Speed Tests and Profiling

- **Hardware & Workload:** Same `8× H200` (`SM90`), `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark`, `sglang.benchmark.serving` (`ISL=1024, OSL=512`, `num_prompts=max(64, 2*C)`, `--flush-cache`, `1 pass per rung`).
- **Launch flags on `+PR3` waterfall row:** Because `PR #5`'s launch hook was not present yet, `+PR3` ran with `+PR2`'s flags plus `--enable-nccl-nvls`, `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072`, and `SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS=32`. The `-23.7%` to `-36.8%` median TTFT drop below therefore reflects NVLS multicast, fused AR+AddRMSNorm+FP8 quant, and `CARv2 mc_out` working together.
- **Base:** `pr2-sm90-dsa-attention-indexer` (`+PR2`) | **Head:** `pr3-sm90-comm-norm-fp8-fusion` (`+PR3`)

### Table A — Incremental PR 3 Throughput (`out tok/s/GPU`)

| C (n) | Stock | +PR2 | +PR3 | Inc / Cum |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | `31.36` | **`32.37`** | `1.032×` / `1.162×` |
| `C=8` (`64`) | `106.43` | `138.39` | **`144.98`** | `1.048×` / `1.362×` |
| `C=16` (`64`) | `153.44` | `219.82` | **`222.80`** | `1.014×` / `1.452×` |
| `C=32` (`64`) | `222.49` | **`325.34`** | `323.04` | `0.993×` / `1.452×` |
| `C=48` (`96`) | `194.75` | `399.82` | **`409.59`** | `1.024×` / `2.103×` |
| `C=64` (`128`) | `224.25` | `451.41` | **`472.41`** | **`1.047×`** / **`2.107×`** |
| **Geomean** | **`128.11`** | **`195.61`** | **`200.70`** | **`1.026×`** / **`1.567×`** |

### Table B — Median Latency (`+PR2` → `+PR3`)

| C (n) | +PR2 TTFT | +PR3 TTFT | +PR2 TPOT | +PR3 TPOT |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `81.0 ms` | **`78.0 ms`** | `3.62 ms` | **`3.52 ms`** |
| `C=8` (`64`) | `106.1 ms` | **`103.1 ms`** | `6.46 ms` | **`6.23 ms`** |
| `C=16` (`64`) | `379.8 ms` | **`284.7 ms`** (`-25.0%`) | `7.79 ms` | **`7.55 ms`** |
| `C=32` (`64`) | `834.9 ms` | **`527.5 ms`** (`-36.8%`) | `9.42 ms` | **`9.30 ms`** |
| `C=48` (`96`) | `1,080.9 ms` | **`819.4 ms`** (`-24.2%`) | `11.47 ms` | `11.52 ms` |
| `C=64` (`128`) | `1,452.5 ms` | **`1,108.2 ms`** (`-23.7%`) | `12.03 ms` | `12.16 ms` |

PR 3 delivers a **`-23.7%` to `-36.8%` median TTFT reduction** at `C=16..64` (`834.9 → 527.5 ms` at `C=32`, `1,452.5 → 1,108.2 ms` at `C=64`) with NVLS multicast (`--enable-nccl-nvls`, `MAX_SIZE_KB=131072`, `MC_BLOCKS=32`), fused AR+AddRMSNorm+FP8 quant, and `CARv2 mc_out` active together.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit) (`ruff` checked).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests) (kernel parity verified via standalone `1×`/`8× H200` scripts against PyTorch FP32 references; registered deterministic guard unit suite lands in PR 5).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations) (consolidated in showcase branch `ml4-h200-sm90-all-prs`).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
