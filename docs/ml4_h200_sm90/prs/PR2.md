<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: pr1-sm90-xdec-moe | Head branch: pr2-sm90-dsa-attention-indexer -->
<!-- Title: [Perf] [NVIDIA] attention: Add SM90 DSA union-8 Q8KV8 prefill, BF16-KV union-4 verify, and P2P NVLink AllGatherV indexer -->

## Motivation

After replacing NVFP4 Marlin MoE with SM90 XDEC in PR 1, `8× H200` (`TP8`) multi-rank traces of `mistralai/Mistral-Large-4-1T-A52B-NVFP4` + `DSpark` exposed three dominant attention/indexer bottlenecks, especially at higher concurrency (`C=32..64`):
1. **DSA sparse prefill attention & KV dequantization:** Stock `flashmla_sparse` on SM90 runs BF16 sparse attention without union-dedup KV sharing across adjacent query groups, inflating KV bandwidth and TTFT at `C=16..64`.
2. **DSA verify attention at `BS >= 32` (`4` verify tokens/request under DSpark):** Stock FA3 / Triton verify attention re-reads overlapping sparse KV pages (`topk=2048`) independently for each of the `4` verify tokens per request, causing verify attention to dominate step latency at `C=48/64` (`med_tpot` jumped from `9.70 ms` at `C=32` to `19.57 ms` at `C=48` and `21.43 ms` at `C=64` on `+PR1`).
3. **Replicated DSA indexer compute & metadata overhead:** Under `TP8`, all 8 ranks redundantly projected and scored the full indexer token batch, and FA3 / DSA metadata setup launched small glue ops per layer inside CUDA graphs.

## Modifications

This is **PR 2 of 5** in our cumulative `8× H200` (`SM90`) optimization stack (branch `pr2-sm90-dsa-attention-indexer`, stacked on PR 1; `27 files, +6,573/-114`).

- **SM90 BF16-KV Union-4 Sparse MLA Verify Kernel (`python/sglang/kernels/jit/csrc/sparse_mla_bf16_union_verify_sm90/`, `python/sglang/kernels/ops/attention/sparse_mla_bf16_union_verify_sm90.py`):**
  - Cooperative `B_K=64` (KV-block tile size 64) SM90 WGMMA kernel that groups each request's `G=4` verify draft tokens (`union-4`), deduplicates the union of their top-k KV indices (`dedup.cuh`), and loads each shared BF16 KV page once from HBM, preserving BF16 KV precision and FP32 accumulation.
  - Enabled on SM90 DSA verify batches at `BS >= 32` (`dsa_backend.py`) where the deduplicated union beats stock FA3.
- **SM90 Q8KV8 V3 Union-8 Sparse MLA Prefill Kernel & CUDA Union Dedup (`python/sglang/kernels/jit/csrc/sparse_mla_q8kv8_prefill_sm90/`, `python/sglang/kernels/jit/csrc/attention/dsa_union_dedup.cuh`, `python/sglang/kernels/ops/attention/sparse_mla_q8kv8_prefill_sm90.py`, `python/sglang/kernels/ops/attention/dsa/cuda_union_dedup.py`):**
  - Added the `V3` SM90 Q8KV8 `union-8` prefill attention kernel (`entry_v3.cuh`, `kernel_v3.cuh`, grouping 8 query tokens/heads sharing sparse KV pages over `B_K=64` tiles) and CUDA union-dedup path used when `--dsa-prefill-backend flashmla_sparse_q8` is selected (note: **not** enabled by default in PR 2; PR 2 keeps stock BF16 `flashmla_sparse` unless requested via CLI or PR 5's launch defaults hook).
- **TP-Sharded DSA Indexer with Direct P2P NVLink `AllGatherV` (`python/sglang/kernels/jit/csrc/distributed/nvlink_allgatherv_pull.cuh`, `python/sglang/kernels/ops/communication/nvlink_allgatherv_pull.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`):**
  - Shards indexer token work across the `TP8` ranks for large prefill chunks and gathers the resulting top-k index rows over direct NVLink P2P pull (`nvlink_allgatherv_pull.cuh`), avoiding redundant 8× indexer compute on every rank.
- **Hoisted FA3 / DSA Metadata & Decode Graph Glue (`dsa_backend.py`, `dsa_metadata_manager.py`, `dsa_prefill_cuda_graph.py`, `dsa_topk_backend.py`, `dequant_k_cache.py`, `decode_cuda_graph_runner.py`, `mistral_large_4.py`):**
  - Hoisted per-layer DSA/FA3 metadata preparation, in-place query padding, and zero-copy output slices out of the inner layer loop; added fused K-cache dequantization helpers (`dequant_k_cache.py`).
- **Kill switch (`python/sglang/srt/environ.py`):**

| Env Var | Default | Restore Stock | Scope |
|---|---|---|---|
| `SGLANG_ENABLE_SM90_DSA_FAST_PATH` | `True` (SM90 DSA) | `0` | Disables union-4 verify, Q8KV8 prefill, P2P indexer, hoisted meta |

### Generality and Limits
- **Hardware:** NVIDIA Hopper (`SM90`, `sm_90a`) only; direct P2P `AllGatherV` requires single-node NVLink P2P access and falls back cleanly when unavailable.
- **Attention Precision:** The BF16-KV union-4 verify kernel operates on the exact same BF16 KV cache and FP32 accumulators as stock FA3 (summation order only). The Q8KV8 V3 prefill kernel (`--dsa-prefill-backend flashmla_sparse_q8`) quantizes Q/K/V to FP8 during prefill attention; see the paired BF16-vs-Q8KV8 `llm-parity-kl` ablation in PR 5 and the stack README for exact KL and speed numbers.

## Accuracy Tests

- **Kernel Verification (standalone `1×` / `8× H200` scripts):**
  - SM90 BF16-KV union-4 verify (`1× H200`): **22/22** FP32 reference checks PASS + **4/4** CUDA Graph bit-exact replay checks PASS across `G=4`, `topk=2048`, `BS=1..64`.
  - SM90 Q8KV8 V3 union-8 prefill, CUDA union dedup, TP-sharded indexer, and P2P NVLink `AllGatherV` (`1×`/`8× H200`): **PASS** against PyTorch / NCCL references across `M=1..8192` and `TP8`.
- **End-to-End Numerics (`+PR1..+PR5` with `--dsa-prefill-backend flashmla_sparse`, keeping PR 2's BF16-KV union-4 verify and TP-sharded P2P indexer active):**
  - `llm-parity-kl --require-decode-tf` (Text `LongBench-v2` 16p + MM `prompts-mm` 8p): **BOTH GATES `PASS` (`0` failures)** — confirming zero KL-gate regressions under BF16 prefill. (Note: this KL-PASS verification applies only to the BF16 prefill configuration; enabling `flashmla_sparse_q8` fails 5 checks against the BF16 H200 reference — see PR 5.)

## Speed Tests and Profiling

- **Hardware & Workload:** Same `8× H200` (`SM90`), `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark`, `sglang.benchmark.serving` (`ISL=1024, OSL=512`, `num_prompts=max(64, 2*C)`, `--flush-cache`, `1 pass per rung`).
- **Launch flags on `+PR2` waterfall row:** Because `PR #5`'s launch hook was not present yet, `+PR2` was launched with `--dsa-prefill-backend flashmla_sparse_q8 --dsa-decode-backend fa3 --kv-cache-dtype bfloat16` and `SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION=1` (whereas `Stock` and `+PR1` used minimal flags with BF16 `flashmla_sparse`). Consequently, the `+21.5%` geomean and `-23.2%` to `-31.8%` TTFT gains below reflect the switch to FP8 `flashmla_sparse_q8` prefill + `KV_CAT_FUSION=1` alongside PR 2's BF16 union-4 verify and TP-sharded P2P indexer.
- **Base:** `pr1-sm90-xdec-moe` (`+PR1`) | **Head:** `pr2-sm90-dsa-attention-indexer` (`+PR2`)

### Table A — Incremental PR 2 Throughput (`out tok/s/GPU`)

| C (n) | Stock | +PR1 | +PR2 | Inc / Cum |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | `31.18` | **`31.36`** | `1.006×` / `1.126×` |
| `C=8` (`64`) | `106.43` | `135.94` | **`138.39`** | `1.018×` / `1.300×` |
| `C=16` (`64`) | `153.44` | `205.66` | **`219.82`** | **`1.069×`** / `1.433×` |
| `C=32` (`64`) | `222.49` | `286.43` | **`325.34`** | **`1.136×`** / `1.462×` |
| `C=48` (`96`) | `194.75` | `246.54` | **`399.82`** | **`1.622×`** / **`2.053×`** |
| `C=64` (`128`) | `224.25` | `283.31` | **`451.41`** | **`1.593×`** / **`2.013×`** |
| **Geomean** | **`128.11`** | **`161.03`** | **`195.61`** | **`1.215×`** / **`1.527×`** |

### Table B — Median Latency (`+PR1` → `+PR2`)

| C (n) | +PR1 TTFT | +PR2 TTFT | +PR1 TPOT | +PR2 TPOT |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `93.5 ms` | **`81.0 ms`** | `3.66 ms` | **`3.62 ms`** |
| `C=8` (`64`) | `118.8 ms` | **`106.1 ms`** | `6.63 ms` | **`6.46 ms`** |
| `C=16` (`64`) | `494.4 ms` | **`379.8 ms`** | `8.02 ms` | **`7.79 ms`** |
| `C=32` (`64`) | `1,225.0 ms` | **`834.9 ms`** | `9.70 ms` | **`9.42 ms`** |
| `C=48` (`96`) | `1,568.5 ms` | **`1,080.9 ms`** | `19.57 ms` | **`11.47 ms`** |
| `C=64` (`128`) | `1,925.5 ms` | **`1,452.5 ms`** | `21.43 ms` | **`12.03 ms`** |

The `+62.2%` (`C=48`) and `+59.3%` (`C=64`) jump comes directly from eliminating the `C=48/64` verify attention cliff (`med_tpot` cut from `19.57 → 11.47 ms` at `C=48` and `21.43 → 12.03 ms` at `C=64`) together with TP-sharded P2P indexer `AllGatherV` and `flashmla_sparse_q8` + `KV_CAT_FUSION=1` (`med_ttft` **`-23.2%` to `-31.8%`** across `C=16..64`).

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit) (`ruff` checked).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests) (kernel parity verified via standalone `1×`/`8× H200` scripts against FP32/PyTorch/NCCL references; registered deterministic guard unit suite lands in PR 5).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations) (consolidated in showcase branch `ml4-h200-sm90-all-prs`).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
