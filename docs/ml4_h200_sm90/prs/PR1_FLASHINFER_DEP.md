<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: main (a9e4548768) | Head branch: pr1-flashinfer-dep -->
<!-- Title: [Upstream-Split Alternative to #1] [Perf] [NVIDIA] moe: Wire SM90 NVFP4 W4A16 XDEC MoE via FlashInfer -->

> **Draft — Upstream-Split Alternative to PR #1 (`pr1-sm90-xdec-moe`)**
>
> **Verification status:** This PR is a **draft packaging** validated by **CPU unit tests (`7/7` in SGLang + `49/49` in the companion FlashInfer PR + AST signature parity) and `ruff` only**. It has **not yet been compiled or run live on GPU** against a built FlashInfer wheel; only the self-contained vendored PR #1 (`pr1-sm90-xdec-moe`) has been benchmarked end-to-end on `8× H200` (and verified on `1× H200`).
>
> This PR illustrates the thin SGLang integration (`377` production LOC, zero vendored CUDA/C++ in SGLang) intended to consume the same SM90 NVFP4 W4A16 XDEC kernels from our companion FlashInfer draft PR:
> - **Companion FlashInfer draft PR:** [`PierreNowak/flashinfer-sm90-nvfp4-moe#1`](https://github.com/PierreNowak/flashinfer-sm90-nvfp4-moe/pull/1) (stacked on [`flashinfer-ai/flashinfer#9837`](https://github.com/flashinfer-ai/flashinfer/pull/9837))
> - **Tested single-repo equivalent:** PR #1 (`pr1-sm90-xdec-moe`, `+5,797` LOC), which vendors the same kernels and was used for all `1× H200` and `8× H200` GPU measurements.

---

## Motivation

On `8× NVIDIA H200` (`SM90`, `TP8`), serving `mistralai/Mistral-Large-4-1T-A52B-NVFP4` (`71` MoE layers, `E=128` routed experts, `top_k=4`, `H=6144`, `I_local=768`) falls back to `--moe-runner-backend marlin`, which accounts for **~37–39% of GPU step time** (`36.8–36.9%` in `MoE_Marlin_Routed`, `~39.1%` including reduce/align/act) on stock `a9e4548768` (`C=32` prefill trace).

Because all `27,264` routed NVFP4 expert weight-scale matrices in `Mistral-Large-4-1T-A52B-NVFP4` have non-zero E4M3 scales in `[3.25, 448.0]` (`max/min <= 137.85 <= 224`), they pack with exact E4M3 scale re-encoding into the SM90 persistent NVFP4 W4A16 XDEC kernel format (`BF16` activations, `FP32` accumulation, fused gate/up + SwiGLU + down + optional shared-expert residual add). Keeping the CUDA/C++ kernels in FlashInfer (`flashinfer.fused_moe.sm90_nvfp4_w4a16`) and wiring only the thin ModelOpt / DeepSeek-V2 glue in SGLang avoids duplicating ~5,400 lines of Hopper PTX/TMA kernel code across repositories.

## Modifications

Branch `pr1-flashinfer-dep` (base `a9e4548768`; **3 production files `+377/-0`** + 1 CPU unit test):

- **`python/sglang/srt/layers/quantization/modelopt_quant.py` (`+324/-0`):**
  - Imports `flashinfer.fused_moe.sm90_nvfp4_w4a16 as _fi_xdec` behind a clean `try / except ImportError` guard.
  - Verifies both symbol availability (`MAX_LOCAL_EXPERTS`, `prepare_sm90_nvfp4_w4a16_weights`, `get_sm90_nvfp4_w4a16_moe_workspace`, `sm90_nvfp4_w4a16_moe`, `sm90_nvfp4_w4a16_moe_prefill_min_tokens`) and the extended `flashinfer-sm90-nvfp4-moe#1` parameter contract (`max_local_experts`, `residual`, `out_accumulated`, `global_scale_is_divisor`).
  - Falls back cleanly to stock Marlin with a single rank-0 `INFO` log when running against an older FlashInfer wheel without `flashinfer#9837` + `PierreNowak/flashinfer-sm90-nvfp4-moe#1`, or when any hardware (`SM90`), dtype (`BF16`), shape, scale-range, or deterministic-inference precondition is unmet.
  - Repacks weights once during `process_weights_after_loading`, releases raw weight/scale tensors to keep a single canonical copy in VRAM, reserves the prefill workspace (`get_sm90_nvfp4_w4a16_moe_workspace(..., max_local_experts=((E + 31) // 32) * 32)`) outside CUDA graph capture, and dispatches `sm90_nvfp4_w4a16_moe` in `_apply_sm90_xdec`.
- **`python/sglang/srt/models/deepseek_v2.py` (`+47/-0`):**
  - Wires optional fused shared-expert output accumulation (`_xdec_pending_out` / `_xdec_pending_out_accumulated` / `_xdec_pending_residual`) into `DeepseekV2MoE.forward` when `use_sm90_xdec_moe` is active, avoiding a standalone residual addition launch.
- **`python/sglang/srt/environ.py` (`+6/-0`):**
  - Adds `SGLANG_ENABLE_SM90_XDEC_MOE` (default `True`, auto-gated to SM90 + `modelopt_fp4` + compatible FlashInfer; disabled under `--enable-deterministic-inference`) and `SGLANG_SM90_XDEC_PREFILL_MIN_TOKENS` (default `0`, shape-based auto threshold).
- **`test/registered/unit/layers/quantization/test_modelopt_sm90_xdec_flashinfer_import.py`:**
  - CPU unit test covering graceful fallback with once-logging when `flashinfer.fused_moe.sm90_nvfp4_w4a16` is absent or lacks extended kwargs, deterministic/env/SM90 guards, binding/dispatch (including fused shared-expert accumulation, aliased residual, EP `local_route_fraction`, and packing `ValueError` fallback), and verbatim AST signature parity against `flashinfer/fused_moe/sm90_nvfp4_w4a16.py`.

### Kill Switches & Environment Variables

| Env Var | Default | Restore Stock | Scope |
|---|---|---|---|
| `SGLANG_ENABLE_SM90_XDEC_MOE` | `True` (SM90 + FlashInfer) | `0` | Restores stock Marlin; off in deterministic mode |
| `SGLANG_SM90_XDEC_PREFILL_MIN_TOKENS` | `0` (shape-auto) | `0` | Overrides decode→prefill switchover token count |

## Verification & Benchmarks

### CPU Unit Tests & Lint
- SGLang draft PR: `pytest -v test/registered/unit/layers/quantization/test_modelopt_sm90_xdec_flashinfer_import.py`: **`7 passed, 3 subtests passed`** (including verbatim AST symbol & signature verification against `flashinfer-sm90-nvfp4-moe/flashinfer/fused_moe/sm90_nvfp4_w4a16.py`).
- Companion FlashInfer draft PR (`PierreNowak/flashinfer-sm90-nvfp4-moe#1`): **`49/49` CPU unit tests passed**.
- `uvx ruff check --select F401,F821,F823,E9` on all 4 modified/added Python files: **`All checks passed!`**.

### Reference `8× H200` Speedup (Measured on PR #1 — Not Yet Re-Run via FlashInfer Wheel)
> **Note:** The numbers below were measured on **PR #1 (`pr1-sm90-xdec-moe`)**, which executes the same SM90 XDEC CUDA kernels vendored in-tree. End-to-end GPU compilation and execution of this thin FlashInfer-dependency draft (`pr1-flashinfer-dep`) against a built FlashInfer wheel remains to be verified.

Measured on `8× NVIDIA H200 SXM` (`SM90`, `TP8`) running `mistralai/Mistral-Large-4-1T-A52B-NVFP4` + `DSpark` (`sglang.benchmark.serving`, `ISL=1024, OSL=512`, `num_prompts=max(64, 2*C)`, `--flush-cache`, identical minimal flags). Throughput in `out tok/s/GPU`; TTFT and TPOT are medians.

| C (n) | Stock | +XDEC | Gain | TTFT (S → +XDEC) | TPOT (S → +XDEC) |
|---|---:|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | **`31.18`** | **`1.119×`** | `127.1 → 93.5 ms` | `4.06 → 3.66 ms` |
| `C=8` (`64`) | `106.43` | **`135.94`** | **`1.277×`** | `163.5 → 118.8 ms` | `8.46 → 6.63 ms` |
| `C=16` (`64`) | `153.44` | **`205.66`** | **`1.340×`** | `672.1 → 494.4 ms` | `10.64 → 8.02 ms` |
| `C=32` (`64`) | `222.49` | **`286.43`** | **`1.287×`** | `1,814.1 → 1,225.0 ms` | `13.10 → 9.70 ms` |
| `C=48` (`96`) | `194.75` | **`246.54`** | **`1.266×`** | `1,960.2 → 1,568.5 ms` | `24.66 → 19.57 ms` |
| `C=64` (`128`) | `224.25` | **`283.31`** | **`1.263×`** | `3,016.9 → 1,925.5 ms` | `26.03 → 21.43 ms` |
| **Geomean** | **`128.11`** | **`161.03`** | **`1.257×`** | — | — |
