<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: pr4-sm90-smallm-gemm-topk | Head branch: pr5-ml4-dspark-runtime-defaults -->
<!-- Title: [Perf] [NVIDIA] model: Add Mistral Large 4 & DSpark SM90 runtime opts, defaults hook, and deterministic guards -->

## Motivation

Even with PRs 1–4 in place, two gaps remained for production `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark` serving on `8× H200` (`SM90`):
1. **Model & DSpark runtime overhead:** `Mistral-Large-4` runs SSMax log-scaling on queries (`72` layers), allocates fresh `new_zeros` NoPE buffers per step, runs DSpark's `3`-layer DFlash draft (predicting `3` draft tokens in parallel in a single forward pass) + `lm_head` without FP8 draft `lm_head`, vocab-parallel draft logit handling, or FA3 draft metadata glue, and executes independent `k_cache`/indexer ops serially instead of overlapping on an alternate CUDA stream.
2. **Launch ergonomics & deterministic safety:** Enabling the full SM90 recipe previously required ~25 CLI/environment variables, and `--enable-deterministic-inference` / RL on-policy targets needed an automatic guard that cleanly disables all non-batch-invariant SM90 fast paths (following SGLang's `muse_spark_hook.py` pattern).

## Modifications

This is **PR 5 of 5** (final PR of the 5-PR stack; branch `pr5-ml4-dspark-runtime-defaults`, stacked on PR 4; `14 files, +1,140/-22`).

- **Mistral Large 4 & DSpark SM90 Runtime Optimizations (`python/sglang/kernels/ops/attention/ssmax.py`, `mistral_large_4.py`, `dspark.py`, `dspark_mla.py`, `dflash_utils.py`, `flashattention_backend.py`, `dsa_indexer.py`, `decode_cuda_graph_runner.py`):**
  - Added fused Triton `ssmax` scaling (`ssmax.py`, Triton-only), static zero buffers for NoPE tensors, alternate-stream overlap in `mistral_large_4.py`, FA3 draft metadata glue (`flashattention_backend.py`, `decode_cuda_graph_runner.py`), FP8 draft `lm_head` (`dspark.py`), vocab-parallel draft logits (`dspark_mla.py`), and fused verify helpers (`dflash_utils.py`).
- **Model-Scoped SM90 Launch Defaults & Deterministic Guards (`python/sglang/srt/arg_groups/mistral_large_4_hook.py`, `pipeline.py`, `speculative_hook.py`):**
  - Registered `apply_mistral_large_4_env_defaults` in the arg-resolution pipeline (runs before `handle_gpu_memory_settings` and `handle_deterministic_inference`, matching `apply_muse_spark_env_defaults`).
  - Only fires on `SM90` (`get_platform().is_sm90`) for `MistralLarge4ForCausalLM` / `MistralLarge4ForConditionalGeneration` (including Pixtral checkpoints).
  - Under `--enable-deterministic-inference` or `--rl-on-policy-target`, automatically turns OFF all 5 SM90 kill switches (`MISTRAL_LARGE_4_SM90_KILL_SWITCHES`) with a warning log and skips all launch/env overrides.
  - Otherwise sets only unset user flags/envs (any explicit CLI flag or env var always takes precedence):
    - Launch defaults: `kv_cache_dtype="bfloat16"`, `dsa_prefill_backend="flashmla_sparse_q8"`, `dsa_decode_backend="fa3"`, `speculative_draft_attention_backend="fa3"`, `speculative_dspark_lm_head_dtype="fp8"`.
    - Env defaults: `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072`, `SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS=32`, `SGLANG_ENABLE_FP8_BLOCK_GEMV=True`, `SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION=True`, `SGLANG_OPT_DFLASH_TP_AUX_FC=True`, `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=True`, plus `NCCL_CUMEM_ENABLE=1` and `NCCL_NVLS_ENABLE=1` for single-node `TP > 1`.
- **Unit Tests (`test/registered/unit/batch_invariant_ops/test_sm90_ml4_deterministic_guards.py`):**
  - Added 11 unit tests verifying SM90 scoping, non-SM90 no-op, explicit CLI/env precedence, kill-switch behavior, and full deterministic-mode disabling across all 5 PR switches.

### Kill-Switch Table (Full 5-PR Stack)

| Env Var | PR | Stock | Default | Restore |
|---|---|---|---|---|
| `SGLANG_ENABLE_SM90_XDEC_MOE` | PR 1 | N/A | `True` | `0` |
| `SGLANG_ENABLE_SM90_DSA_FAST_PATH` | PR 2 | N/A | `True` | `0` |
| `SGLANG_ENABLE_SM90_COMM_NORM_FUSION` | PR 3 | N/A | `True` | `0` |
| `SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS` | PR 4 | N/A | `True` | `0` |
| `SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS` | PR 5 | N/A | `True` | `0` |

> **Reviewer Note on `dsa_prefill_backend` Default (`flashmla_sparse_q8` vs BF16 `flashmla_sparse`):**
> PR 5 currently defaults `dsa_prefill_backend="flashmla_sparse_q8"` (SGLang's SM90-only FP8 sparse prefill backend, documented as an optional H200 pairing in SGLang's `GLM-5.3-Flash` recipe, yielding `+3.4%` at `C=16`, `-0.15%` at `C=32`, `+7.3%` at `C=48`, and `+7.1%` at `C=64` — `+3.5%` geomean — plus up to `-27%` median TTFT at `C=32`, `804.1 → 583.4 ms`, and `-25%` at `C=64`, `1,401.9 → 1,050.4 ms` on a BF16 KV cache). Because H200 Stock defaults to BF16 (`flashmla_sparse`) — unlike Blackwell (`B300`, `GB300`) and Vera Rubin, where official Mistral-Large-4 recipes default to FP8 attention + `fp8_e4m3` KV cache — comparing FP8 prefill against a BF16 Stock reference (plus Hopper FP8 WGMMA's shorter internal accumulation) **fails 5 checks** across the two `llm-parity-kl --require-decode-tf` gates (listed in full below). A controlled single-flag ablation on the exact same PR 5 build with `--dsa-prefill-backend flashmla_sparse` (BF16 prefill attention) passes both Text and Multimodal KL gates with `0` failures (`1.847×` serving geomean). Both configurations are reported side-by-side below; switching the default to BF16 is a 1-line change at `mistral_large_4_hook.py:131`.

## Accuracy Tests

All accuracy, KL, and sampling exactness checks were run on `8× H200` (`TP8`) against Stock `main` (`a9e4548768`):

### 1. `llm-parity-kl --require-decode-tf`

The 5 strict KL-gate failures on `+PR5` default (`flashmla_sparse_q8`) are:
- **Text (`gate_text.json`, 2 failures):** `decode_tf fwd_median` `0.00966 > 0.00939` (`+0.00027`) and `prefill top1_diff` `14.18% > 13.24%` (`+0.94 pp`).
- **Multimodal (`gate_mm.json`, 3 failures):** `decode_tf fwd_mean` `0.01205 > 0.01194` (`+0.00011`), `prefill fwd_mean` `0.01269 > 0.01098` (`+0.00171`), and `decode_tf fwd_p99` `0.14179 > 0.14036` (`+0.00143`).

#### Text (`THUDM/LongBench-v2`, 16 prompts)

| Arm (vs `main`) | Prefill (med / top1) | Decode-TF med | Decode-TF (JSD / top1) | Verdict |
|---|---:|---:|---:|---|
| `main_r2` (floor) | `0.00505` / `11.74%` | `0.00439` | `0.02201` / `9.47%` | Noise floor |
| **`+PR5` BF16 attn** | **`0.00523` / `11.70%`** | **`0.00503`** | **`0.02186` / `8.50%`** | **PASS (`0` fail)** |
| `+PR5` Default (Q8KV8) | `0.00983` / `14.18%` | `0.00966` | `0.02941` / `9.77%` | FAIL (`2` checks) |

#### Multimodal (`prompts-mm`, 8 prompts)

| Arm (vs `main`) | Prefill (mean / JSD) | Decode-TF mean | Decode-TF (JSD / top1) | Verdict |
|---|---:|---:|---:|---|
| `main_r2` (floor) | `0.00598` / `0.00147` | `0.00694` | `0.00169` / `3.12%` | Noise floor |
| **`+PR5` BF16 attn** | **`0.00659` / `0.00162`** | **`0.00676`** | **`0.00161` / `2.93%`** | **PASS (`0` fail)** |
| `+PR5` Default (Q8KV8) | `0.01269` / `0.00308` | `0.01205` | `0.00295` / `4.49%` | FAIL (`3` checks) |

### 2. Downstream Accuracy, Exactness & Deterministic Guards
- **Paired `sgl-eval gsm8k` (`n=1319`, `T=1.0, top_p=0.95, reasoning_effort=low, seed=1, num_threads=64`, measured on `+PR5` default `flashmla_sparse_q8`):**
  - Stock `main` (`a9e4548768`): **`96.59%`** (`0.00%` error, `100.0%` stop, `159.3s @ 1,533.7 tok/s`).
  - `+PR5` (Q8KV8 default): **`96.06%`** (`0.00%` error, `99.92%` stop, `90.3s @ 3,031.5 tok/s` = **`1.98×` eval throughput**; `z = -0.72`, within 1σ binomial noise).
- **`T=1.0` DSpark Rejection-Sampling Exactness (`n=128`, measured on `+PR5` default `flashmla_sparse_q8`):** **`PASS`** (`passed_vs_ref=true`, `mean_tvd_t0=0.0`, `mean_tvd_decode_t1=0.0468`, `max_abs_z_top1_decode_t1=1.77`, `min_exact_binom_p=0.0809`).
- **Deterministic-Inference Guards (`1× H200`, `pytest test/registered/unit/batch_invariant_ops/test_sm90_ml4_deterministic_guards.py`):** **`11/11 PASS`**.

## Speed Tests and Profiling

- **Hardware:** `8× NVIDIA H200 SXM` (`SM90`), `Mistral-Large-4-1T-A52B-NVFP4` + `DSpark`
- **Launch command:** `Stock` and `+PR5` Default (`flashmla_sparse_q8`, auto-configured by `mistral_large_4_hook.py`) ran with the identical minimal command below and zero extra flags/envs; `+PR5 BF16` added only `--dsa-prefill-backend flashmla_sparse`:
  ```bash
  python3 -m sglang.launch_server \
    --model-path /mnt/ml4/models/Mistral-Large-4-1T-A52B-NVFP4 \
    --tp-size 8 --mem-fraction-static 0.85 \
    --speculative-algorithm DSPARK --max-running-requests 64 \
    --reasoning-parser auto --tool-call-parser auto \
    --enable-metrics --enable-cache-report
  ```

### 1. Full-Stack `sglang.benchmark.serving` (`ISL=1024, OSL=512`, `--flush-cache`)

#### Table 1A — Throughput (`out tok/s/GPU`)

| C (n) | Stock | +PR4 | +PR5 BF16 | +PR5 Def | Gain (Def / BF16) |
|---|---:|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | `39.08` | `49.85` | **`50.55`** | **`1.815×`** / `1.790×` |
| `C=8` (`64`) | `106.43` | `159.02` | `177.56` | **`181.60`** | **`1.706×`** / `1.668×` |
| `C=16` (`64`) | `153.44` | `241.33` | `258.52` | **`267.43`** | **`1.743×`** / `1.685×` |
| `C=32` (`64`) | `222.49` | `345.47` | **`367.68`** | `367.14` | `1.650×` / **`1.653×`** |
| `C=48` (`96`) | `194.75` | `423.85` | `428.49` | **`459.68`** | **`2.360×`** / `2.200×` |
| `C=64` (`128`) | `224.25` | `482.27` | `486.52` | **`521.23`** | **`2.324×`** / `2.170×` |
| **Geomean** | **`128.11`** | **`217.52`** | **`236.59`** | **`244.94`** | **`1.912×`** / **`1.847×`** |

Incremental `+PR5 / +PR4` throughput lift (6-point geomean):
- **`+PR5 Default` (`flashmla_sparse_q8`) vs `+PR4`:** `1.294×` (`C=1`), `1.142×` (`C=8`), `1.108×` (`C=16`), `1.063×` (`C=32`), `1.085×` (`C=48`), `1.081×` (`C=64`) — **`1.126×`** (**`+12.6%`**) 6-point geomean.
- **`+PR5 BF16` (`--dsa-prefill-backend flashmla_sparse`) vs `+PR4`:** **`1.088×`** (**`+8.8%`**) 6-point geomean (note: this also reverts `+PR2..+PR4`'s FP8 prefill back to BF16).

#### Table 1B — Median Latency (`Stock` → `+PR5 Default`)

| C (n) | Stock TTFT | +PR5 TTFT | Stock TPOT | +PR5 TPOT |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `127.1 ms` | **`70.4 ms`** | `4.06 ms` | **`2.24 ms`** |
| `C=8` (`64`) | `163.5 ms` | **`90.3 ms`** | `8.46 ms` | **`4.99 ms`** |
| `C=16` (`64`) | `672.1 ms` | **`327.9 ms`** | `10.64 ms` | **`6.55 ms`** |
| `C=32` (`64`) | `1,814.1 ms` | **`583.4 ms`** | `13.10 ms` | **`8.05 ms`** |
| `C=48` (`96`) | `1,960.2 ms` | **`682.2 ms`** | `24.66 ms` | **`10.36 ms`** |
| `C=64` (`128`) | `3,016.9 ms` | **`1,050.4 ms`** | `26.03 ms` | **`11.18 ms`** |

### 2. Paired Real Coding Workload (`agentx-harness`, `256k`, Host HiCache `140 GB/rank write_back`, `300s/rung`, `0` errors)

Both Stock and `+PR5` (running `PR #5`'s default `flashmla_sparse_q8` prefill backend) were launched with identical HiCache flags (`--enable-hierarchical-cache --hicache-size 140 --hicache-write-policy write_back`; `--hicache-size` is decimal GB). Note two experimental caveats: (1) we ran `--benchmark-duration 300` (`5 min/rung`, `n=1`) instead of `agentx-harness`'s `900s` minimum / `1,800s` official default to bound GPU cost across 12 runs, and (2) at `C=48/64`, the `140 GB/rank` L2 HiCache pool fills and GPU HBM (`437k` tokens) throttles active requests, causing absolute throughput to drop below the `C=32` peak (`C ≤ 32` is the healthy single-node sweet spot).

#### Table 2A — Throughput & Interactivity (`out tok/s/GPU`, `p50 tok/s/user`)

| C | Stock out/GPU | +PR5 out/GPU | Gain | Stock p50 | +PR5 p50 |
|---|---:|---:|---:|---:|---:|
| `C=1` | `16.20` | **`21.46`** | **`1.32×`** | `119.4` | **`225.0`** (`1.88×`) |
| `C=8`\* | `20.55` | **`28.26`** | **`1.38×`** | `133.3` | **`226.2`** (`1.70×`) |
| `C=16` | `14.71` | **`32.82`** | **`2.23×`** | `130.2` | **`243.6`** (`1.87×`) |
| `C=32` | `17.81` | **`41.56`** | **`2.33×`** | `102.9` | **`176.0`** (`1.71×`) |
| `C=48` | `8.20` | **`26.90`** | **`3.28×`** | `51.5` | **`146.5`** (`2.85×`) |
| `C=64` | `5.86` | **`19.33`** | **`3.30×`** | `102.1` | **`151.1`** (`1.48×`) |
| **Geomean (`C=1..32`, rec.)** | `17.19` | **`30.16`** | **`1.755×`** | `120.9` | **`216.2`** (**`1.788×`**) |
| **Geomean (`C=1..64`, all)** | `12.70` | **`27.47`** | **`2.163×`** | `101.9` | **`190.8`** (**`1.872×`**) |

#### Table 2B — Median TTFT, Cache Hit (`ss_hit`), & Valid Requests

| C | Stock TTFT | +PR5 TTFT | Stock Hit | +PR5 Hit | Reqs (S / +PR5) |
|---|---:|---:|---:|---:|---:|
| `C=1` | `427.8 ms` | **`286.7 ms`** | `94.3%` | `95.5%` | `68` / `76` |
| `C=8`\* | `1,093.0 ms` | **`356.6 ms`** | `97.0%` | `94.6%` | `9`\* / `34` |
| `C=16` | `447.4 ms` | `532.5 ms` | `91.4%` | `92.2%` | `38` / `43` |
| `C=32` | `17.21 s` | **`3.69 s`** (`4.66×`) | `86.0%` | `88.3%` | `50` / `74` |
| `C=48` | `93.65 s` | **`28.64 s`** | `57.2%` | `79.0%` | `41` / `98` |
| `C=64` | `114.63 s` | **`48.08 s`** | `47.3%` | `59.7%` | `32` / `81` |

\*At `C=8`, the Stock `300s` run completed `9` long-generation requests (high token count/request) vs `34` on `+PR5`; throughput and interactivity both still improved cleanly (`1.38×` and `1.70×`).

## Checklist

- [x] Format your code according to the [Format code with pre-commit](https://docs.sglang.io/developer_guide/contribution_guide.html#format-code-with-pre-commit) (`ruff` checked).
- [x] Add unit tests according to the [Run and add unit tests](https://docs.sglang.io/developer_guide/contribution_guide.html#run-and-add-unit-tests) (`test/registered/unit/batch_invariant_ops/test_sm90_ml4_deterministic_guards.py`: `11/11 PASS`).
- [ ] Update documentation according to [Write documentations](https://docs.sglang.io/developer_guide/contribution_guide.html#write-documentations) (consolidated in showcase branch `ml4-h200-sm90-all-prs`).
- [x] Provide accuracy and speed benchmark results according to [Test the accuracy](https://docs.sglang.io/developer_guide/contribution_guide.html#test-the-accuracy) and [Benchmark the speed](https://docs.sglang.io/developer_guide/contribution_guide.html#benchmark-the-speed).
- [x] Follow the SGLang code style [guidance](https://docs.sglang.io/developer_guide/contribution_guide.html#code-style-guidance).
