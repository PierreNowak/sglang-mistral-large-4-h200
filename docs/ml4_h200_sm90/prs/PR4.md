<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: pr3-sm90-comm-norm-fp8-fusion | Head branch: pr4-sm90-smallm-gemm-topk -->
<!-- Title: [Perf] [NVIDIA] gemm: Add SM90 small-M Hopper MLA BMM, expanded tiny_gemm, fused FP8 block-GEMV, and 1-group softmax topk -->

## Motivation

In low-to-medium concurrency decode/verify (`C=1..32`, `BS=1..32` × `4` DSpark verify tokens = `M=4..128`), `8× H200` (`TP8`) traces of `Mistral-Large-4-1T-A52B-NVFP4` showed substantial latency lost in small-M GEMMs and MoE routing:
1. **Small-M BF16 MLA BMM (`q_nope @ k_b_proj` and `attn_out @ v_b_proj`):** Under `TP8`, each rank has `8` local heads (`B=8`, `K=128/512`, `N=512/128`) and small `M=1..128`; cuBLAS batched GEMM under-utilizes Hopper's `132` SMs at these skinny shapes.
2. **Small-M FP8 block-wise GEMMs (`q_a`, `wq_b`, `o_proj`, shared MLP, indexer projections):** Stock `fp8_block_gemm` pays separate activation-quantization launches and cuBLASLt dispatch overhead at decode/verify `M`.
3. **MoE router top-k (`E=128, top_k=4, n_group=1`):** `Mistral-Large-4` uses a single routing group (`n_group=1`, softmax scoring, no group bias), which fell through to multi-kernel PyTorch `softmax` + `topk` + normalization (`~4` launches × `71` MoE layers = `284` launches/step) instead of `moe_fused_gate`.

## Modifications

This is **PR 4 of 5** in our cumulative `8× H200` (`SM90`) optimization stack (branch `pr4-sm90-smallm-gemm-topk`, stacked on PR 3; `11 files, +1,186/-62`).

- **SM90 Small-M Hopper MLA BMM (`python/sglang/kernels/jit/csrc/gemm/hopper_mla_bmm_bf16.cuh`, `python/sglang/kernels/ops/gemm/hopper_mla_bmm_bf16.py`, `forward_mla.py`):**
  - Added a specialized SM90 BF16 batched GEMM kernel with FP32 accumulation for MLA's `B=8` small-`M` `q_nope` absorption and `v_b_proj` readout shapes, falling back to `torch.bmm` outside its gated `(B, M, N, K)` envelope.
- **Fused Activation Quantization inside `hopper_fp8_block_gemv` & Expanded `tiny_gemm` (`python/sglang/kernels/jit/csrc/gemm/hopper_fp8_block_gemv.cuh`, `hopper_fp8_block_gemv.py`, `tiny_gemm.py`, `fp8_utils.py`, `dsa_indexer.py`, `mistral_large_4.py`):**
  - Extended `hopper_fp8_block_gemv` to accept BF16 activations directly with inline FP8 E4M3 group quantization (saving a separate quant launch + HBM round-trip on small-M FP8 linears).
  - Widened `tiny_gemm` coverage: `tiny_gemm.py` widens `tiny_router_gemm_max_tokens` (`16 → 128` on SM90), paired with small-M routing in `dsa_indexer.py` (`M <= 128`) and `mistral_large_4.py` (`kv_a_proj_with_mqa`, `M <= 32`).
- **Single-Launch 1-Group Softmax `moe_fused_gate` (`python/sglang/srt/layers/moe/topk.py`):**
  - Added a single-launch SM90 fused softmax top-k path for `n_group=1` (`E=128, top_k=4`, renormalized) matching `Mistral-Large-4` routing semantics, eliminating `~213` extra PyTorch routing launches per forward pass across `71` MoE layers.
- **Kill switch (`python/sglang/srt/environ.py`):**

| Env Var | Default | Restore Stock | Scope |
|---|---|---|---|
| `SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS` | `True` (SM90) | `0` | Disables MLA BMM, `tiny_gemm`, fused GEMV quant, 1-group topk |

### Generality and Limits
- **Hardware:** NVIDIA Hopper (`SM90`, `sm_90a`) only for all paths in this PR, including the 1-group softmax `moe_fused_gate` fast path (gated on `get_platform().is_sm90` and `router_logits.shape[1] <= 512`).
- **Precision:** All BF16 MLA BMM and `tiny_gemm` paths keep BF16 inputs and FP32 accumulation. Fused `hopper_fp8_block_gemv` applies the exact same 128-element E4M3 quantization scheme already used by stock `fp8_block_gemm`.

## Accuracy Tests

- **1× H200 Kernel Verification (standalone scripts):** Verified SM90 small-M Hopper MLA BMM, fused-quant `hopper_fp8_block_gemv`, expanded `tiny_gemm`, and 1-group softmax `moe_fused_gate` against PyTorch FP32 / stock references across all gated shapes (`M=1..128`, `E=128, top_k=4`): **PASS**.
- **End-to-End Numerics (`+PR1..+PR5` with `--dsa-prefill-backend flashmla_sparse`):**
  - `llm-parity-kl --require-decode-tf` (Text `LongBench-v2` 16p + MM `prompts-mm` 8p): **BOTH GATES `PASS` (`0` failures)**.

## Speed Tests and Profiling

- **Hardware & Workload:** Same `8× H200` (`SM90`), `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark`, `sglang.benchmark.serving` (`ISL=1024, OSL=512`, `num_prompts=max(64, 2*C)`, `--flush-cache`, `1 pass per rung`).
- **Launch flags on `+PR4` waterfall row:** Because `PR #5`'s launch hook was not present yet, `+PR4` ran with `+PR3`'s flags plus `SGLANG_ENABLE_FP8_BLOCK_GEMV=1` (which `PR #5`'s hook later enables by default on SM90).
- **Base:** `pr3-sm90-comm-norm-fp8-fusion` (`+PR3`) | **Head:** `pr4-sm90-smallm-gemm-topk` (`+PR4`)

### Incremental PR 4 Speedup (`+PR3` → `+PR4`)

Throughput in `out tok/s/GPU`; TPOT is median (`+PR3 → +PR4`).

| C (n) | Stock | +PR3 | +PR4 | Inc / Cum | TPOT (P3 → P4) |
|---|---:|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | `32.37` | **`39.08`** | **`1.207×`** / `1.403×` | `3.52 → 2.92 ms` |
| `C=8` (`64`) | `106.43` | `144.98` | **`159.02`** | **`1.097×`** / `1.494×` | `6.23 → 5.71 ms` |
| `C=16` (`64`) | `153.44` | `222.80` | **`241.33`** | **`1.083×`** / `1.573×` | `7.55 → 7.12 ms` |
| `C=32` (`64`) | `222.49` | `323.04` | **`345.47`** | **`1.069×`** / `1.553×` | `9.30 → 8.66 ms` |
| `C=48` (`96`) | `194.75` | `409.59` | **`423.85`** | `1.035×` / `2.176×` | `11.52 → 11.17 ms` |
| `C=64` (`128`) | `224.25` | `472.41` | **`482.27`** | `1.021×` / `2.151×` | `12.16 → 11.76 ms` |
| **Geomean** | **`128.11`** | **`200.70`** | **`217.52`** | **`1.084×`** / **`1.698×`** | — |

PR 4 provides a **`+20.7%` single-user (`C=1`) latency win** (`med_tpot 3.52 → 2.92 ms`) and **`+6.9%` to `+9.7%` throughput lift** across `C=8..32`.

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit) (`ruff` checked).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests) (kernel parity verified via standalone `1× H200` scripts against PyTorch FP32/stock references; registered deterministic guard unit suite lands in PR 5).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations) (consolidated in showcase branch `ml4-h200-sm90-all-prs`).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
