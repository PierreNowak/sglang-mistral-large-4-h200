# Mistral-Large-4-1T-A52B-NVFP4 + DSpark on 8× NVIDIA H200 (SM90)

**SGLang SM90 serving optimizations for `mistralai/Mistral-Large-4-1T-A52B-NVFP4` (with bundled `DSpark` speculative decoding) on a single `8× NVIDIA H200` (`SM90`, `TP8`) node.**

> **Interactive Walkthrough (`Mistral Large 4 in Motion`):** [**Live animated slides (GitHub Pages)**](https://pierrenowak.github.io/sglang-mistral-large-4-h200/) — interactive slide deck illustrating Stock vs Ours for each PR mechanism.

Upstream cookbooks in SGLang and vLLM previously validated `Mistral-Large-4-1T-A52B-NVFP4` on Blackwell (`B300`, `GB300`) and Vera Rubin rather than Hopper. Inspired by participating in Paradigm's [Muse Spark Open Kernel Challenge](https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge-conclusion) and SGLang's Hopper optimization work (`#52182`), this repo explores bringing NVFP4 + DSpark serving optimizations to Hopper (`8× H200`), packaged as **5 modular, cumulative PRs (`PR #1` → `PR #5`)** on top of upstream `sgl-project/sglang` (`a9e4548768`), with automatic fallback under `--enable-deterministic-inference`.

- **Hardware:** `8× NVIDIA H200 SXM` (`SM90`, 141 GB HBM3e/GPU, 1.54 TiB (`1,574 GiB`) Host RAM, NVLink-4 / NVLS)
- **Launch configuration:** The 5-PR stack requires no custom optimization flags or environment variables for the standard serving path (command below), where `PR #5`'s `mistral_large_4_hook.py` defaults to FP8 prefill attention (`dsa_prefill_backend="flashmla_sparse_q8"`). For strict `llm-parity-kl` compliance (BF16 prefill attention), add `--dsa-prefill-backend flashmla_sparse`; for long-context multi-turn coding traces (`agentx-harness`), enable standard SGLang Host HiCache (`--enable-hierarchical-cache --hicache-size 140`).

### Precision Constraints (Hopper vs Blackwell)

All comparisons are against Stock SGLang (`a9e4548768`) on the same `8× H200` (`SM90`) node. We kept Stock H200's BF16 KV cache (SGLang's Hopper default) rather than the FP8 KV cache used by SGLang's Blackwell / Vera Rubin recipes, so `llm-parity-kl` compares BF16 against BF16. With BF16 prefill attention (`--dsa-prefill-backend flashmla_sparse`) the stack passes the strict KL gates; the default FP8 prefill (`flashmla_sparse_q8`) does not:

| Component | Official Blackwell (`SM100`) | Stock Hopper (`H200`) | This Stack (`PR #1`–`#5`) |
|---|---|---|---|
| **Routed MoE** | `W4A4` (FP4 × FP4) | `W4A16` (Marlin BF16 act) | `W4A16` (XDEC BF16 act, `PR #1`) |
| **KV Cache** | `fp8_e4m3` | `BF16` | `BF16` |
| **DSA Decode / Verify** | `FP8` | `BF16` (`fa3`) | `BF16` (`union-4` / `fa3`, `PR #2`) |
| **DSA Prefill** | `FP8` | `BF16` (`flashmla_sparse`) | `FP8` default (`flashmla_sparse_q8`, `PR #5`); `BF16` via 1 flag for strict KL PASS |

We kept MoE (`W4A16`) and KV cache / decode (`BF16`) matched to Stock H200, and took only the first FP8 step on prefill attention (`flashmla_sparse_q8`, reversible via `--dsa-prefill-backend flashmla_sparse`). Lowering KV cache (`fp8_e4m3`) or MoE prefill (`W4A8`) to match Blackwell is left as future work (see Conclusions & Next Steps).

```bash
python3 -m sglang.launch_server \
  --model-path /mnt/ml4/models/Mistral-Large-4-1T-A52B-NVFP4 \
  --tp-size 8 --mem-fraction-static 0.85 \
  --speculative-algorithm DSPARK \
  --max-running-requests 64 \
  --reasoning-parser auto --tool-call-parser auto \
  --enable-metrics --enable-cache-report
```

---

## Stacked PR Breakdown (`PR #1` → `PR #5`)

Each PR is scoped to a single mechanism, auto-gated on SM90 capability, and exposes one kill switch (`=0` restores Stock; auto-disabled under `--enable-deterministic-inference`). The incremental throughput gains below are **6-point geometric means across `C = 1, 8, 16, 32, 48, 64`** on `sglang.benchmark.serving` (**fixed synthetic shape `ISL=1024, OSL=512`**, `num_prompts=max(64, 2*C)`, `--flush-cache`, `1` pass/rung; real long-context `256k` coding traces are measured separately in Suite 2). Note that intermediate rows `+PR2`–`+PR4` explicitly enabled their feature flags before `PR #5`'s launch hook existed — see Suite 1 for exact flags:

| PR | Branch | Key Mechanisms | Measured Gain (Incremental) |
|---|---|---|---|
| **#1** | `pr1-sm90-xdec-moe` | SM90 NVFP4 W4A16 persistent XDEC (eXpert-DECoupled) MoE (`E_local<=160`), `NT=4` decode, fused shared-expert add | **`+25.7%`** geomean (**`+34.0%`** at `C=16`) |
| **#2** | `pr2-sm90-dsa-attention-indexer` | SM90 DSA (DeepSeek Sparse Attention) BF16 union-4 verify (`BS>=32`), Q8KV8 (FP8 Q/K/V) V3 prefill, TP-sharded P2P `AllGatherV` indexer, hoisted FA3 meta | **`+21.5%`** geomean (**`+62.2%`** at `C=48`) |
| **#3** | `pr3-sm90-comm-norm-fp8-fusion` | SM90 NVLS (NVLink SHARP multicast) pull/push `AR+AddRMSNorm+FP8`, CARv2 (`CustomAllReduceV2`) `mc_out`, fused norm+FP8 quant | **`+2.6%`** geomean (**`-36.8%`** `C=32` TTFT) |
| **#4** | `pr4-sm90-smallm-gemm-topk` | SM90 small-M MLA BMM, expanded `tiny_gemm`, fused-quant FP8 block-GEMV, 1-group softmax topk | **`+8.4%`** geomean (**`+20.7%`** at `C=1`) |
| **#5** | `pr5-ml4-dspark-runtime-defaults` | Fused SSMax (Scalable-Softmax), static NoPE (Non-Positional Embedding) zeros, alt-stream overlap, DSpark FP8 LM head, SM90 hook & det guards | **`+8.8%`** BF16 attn\* (**`+12.6%`** Q8KV8 def) |

\*`+PR5 BF16` reverts `+PR2..+PR4`'s FP8 `flashmla_sparse_q8` prefill back to BF16 (`flashmla_sparse`) and still adds `+8.8%` over `+PR4`.

### Kill Switches (`=0` Restores Stock; Auto-Disabled in Deterministic Mode)

| PR | Env Var | Default (SM90 ML4) |
|---|---|---|
| **#1** | `SGLANG_ENABLE_SM90_XDEC_MOE` | `True` |
| **#2** | `SGLANG_ENABLE_SM90_DSA_FAST_PATH` | `True` |
| **#3** | `SGLANG_ENABLE_SM90_COMM_NORM_FUSION` | `True` |
| **#4** | `SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS` | `True` |
| **#5** | `SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS` | `True` |

All 5 PRs are opened individually in stack order on `PierreNowak/sglang-mistral-large-4-h200` (`#1`–`#5`), with write-ups mirrored under `docs/ml4_h200_sm90/prs/PR{1..5}.md`. Because they are stacked linearly on upstream `a9e4548768`, individual PRs or any prefix (`PR #1..#k`) can be reviewed or cherry-picked cleanly.

### Upstream Architecture Note (`PR #1` ↔ FlashInfer)

- **Why `PR #1` looks large vs the upstream split:** For upstream submission, the SM90 NVFP4 W4A16 XDEC CUDA kernel is drafted in our companion FlashInfer PR ([`PierreNowak/flashinfer-sm90-nvfp4-moe#1`](https://github.com/PierreNowak/flashinfer-sm90-nvfp4-moe/pull/1), stacked on [`flashinfer-ai/flashinfer#9837`](https://github.com/flashinfer-ai/flashinfer/pull/9837)), paired with a thin, zero-vendored-CUDA SGLang draft PR ([`PierreNowak/sglang-mistral-large-4-h200#6`](https://github.com/PierreNowak/sglang-mistral-large-4-h200/pull/6), branch `pr1-flashinfer-dep`, `+377` production LOC + CPU unit test). Note that `PR #6` and the FlashInfer PR are **CPU-tested drafts (`7/7` + `49/49` CPU tests & AST signature parity)** and have **not yet been built or benchmarked live on GPU** as a standalone wheel — all `1× H200` and `8× H200` GPU numbers were measured on the vendored `PR #1`.
- The CUDA kernel files are vendored in `PR #1` (`pr1-sm90-xdec-moe`) solely so this stack reproduces out-of-the-box from a single repository without building a custom FlashInfer wheel first.

---

## Benchmark Suite 1: Cumulative PR Waterfall (`sglang.benchmark.serving`)

Workload: `--dataset-name random --random-input-len 1024 --random-output-len 512 --random-range-ratio 1.0 --num-prompts max(64, 2*C) --seed 42 --warmup-requests 0 --flush-cache` (`1 pass per rung`). Throughput in **`out tok/s/GPU`** (total output throughput ÷ 8), with true 6-point geometric means over `C=1, 8, 16, 32, 48, 64`. Both `+PR5` configurations are shown: **BF16 attn** (`--dsa-prefill-backend flashmla_sparse`, which passes all `llm-parity-kl` gates) and **Q8KV8 Default** (`PR #5`'s current `flashmla_sparse_q8` default; see the Numerics section).

**Launch-flag transparency across waterfall rows:**
- **Clean endpoints (`Stock`, `+PR1`, `+PR5`):** `Stock`, `+PR1`, and `+PR5` (Q8KV8 default) ran with identical minimal base flags and zero extra CLI/env flags (auto-configured by `PR #5`'s `mistral_large_4_hook.py`), and `+PR5 BF16` added only `--dsa-prefill-backend flashmla_sparse`. The end-to-end **`1.847×` (BF16 KL-PASS)** and **`1.912×` (Q8KV8 default)** gains stand cleanly.
- **Intermediate rows (`+PR2`, `+PR3`, `+PR4`):** Because `PR #5`'s launch hook was not present yet, intermediate waterfall rows explicitly activated their corresponding feature flags: `+PR2` added `--dsa-prefill-backend flashmla_sparse_q8 --dsa-decode-backend fa3 --kv-cache-dtype bfloat16` + `SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION=1`; `+PR3` added `--enable-nccl-nvls`, `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072`, and `SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS=32`; `+PR4` added `SGLANG_ENABLE_FP8_BLOCK_GEMV=1`.
- **Existing Stock opt-in flags:** Several of those flags (`flashmla_sparse_q8`, `SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION`, `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB`, `SGLANG_ENABLE_FP8_BLOCK_GEMV`, `NCCL_NVLS_ENABLE`) already exist in Stock SGLang as opt-ins, so part of the total gain is reachable on Stock with manual tuning flags; we did not separately ablate "Stock + tuned flags" vs our new kernels.

![Cumulative PR Waterfall — sglang.benchmark.serving](https://github.com/PierreNowak/sglang-mistral-large-4-h200/blob/ml4-h200-sm90-all-prs/docs/ml4_h200_sm90/assets/waterfall_serving.svg?raw=true)

### Table 1A — Cumulative Throughput: `Stock` → `+PR3` (`out tok/s/GPU`)

| C (n) | Stock | +PR1 MoE | +PR2 DSA | +PR3 Comm |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `27.85` | `31.18` | `31.36` | **`32.37`** |
| `C=8` (`64`) | `106.43` | `135.94` | `138.39` | **`144.98`** |
| `C=16` (`64`) | `153.44` | `205.66` | `219.82` | **`222.80`** |
| `C=32` (`64`) | `222.49` | `286.43` | **`325.34`** | `323.04` |
| `C=48` (`96`) | `194.75` | `246.54` | `399.82` | **`409.59`** |
| `C=64` (`128`) | `224.25` | `283.31` | `451.41` | **`472.41`** |
| **Geomean** | `128.11` | `161.03` (`1.257×`) | `195.61` (`1.527×`) | **`200.70`** (**`1.567×`**) |

### Table 1B — Cumulative Throughput: `+PR4` → `+PR5` (`out tok/s/GPU`)

| C (n) | +PR4 GEMM | +PR5 BF16 (KL PASS) | +PR5 Default (Q8KV8) | Gain (BF16 / Q8KV8) |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `39.08` | `49.85` | **`50.55`** | `1.790×` / **`1.815×`** |
| `C=8` (`64`) | `159.02` | `177.56` | **`181.60`** | `1.668×` / **`1.706×`** |
| `C=16` (`64`) | `241.33` | `258.52` | **`267.43`** | `1.685×` / **`1.743×`** |
| `C=32` (`64`) | `345.47` | **`367.68`** | `367.14` | **`1.653×`** / `1.650×` |
| `C=48` (`96`) | `423.85` | `428.49` | **`459.68`** | `2.200×` / **`2.360×`** |
| `C=64` (`128`) | `482.27` | `486.52` | **`521.23`** | `2.170×` / **`2.324×`** |
| **Geomean** | `217.52` (`1.698×`) | `236.59` (**`1.847×`**) | **`244.94`** (**`1.912×`**) | `+84.7%` / **`+91.2%`** |

### Table 1C — Median Latency (`Stock` vs `+PR5` Default Q8KV8)

| C (n) | Stock TTFT | +PR5 TTFT (Q8KV8) | Stock TPOT | +PR5 TPOT (Q8KV8) |
|---|---:|---:|---:|---:|
| `C=1` (`64`) | `127.1 ms` | **`70.4 ms`** | `4.06 ms` | **`2.24 ms`** |
| `C=8` (`64`) | `163.5 ms` | **`90.3 ms`** | `8.46 ms` | **`4.99 ms`** |
| `C=16` (`64`) | `672.1 ms` | **`327.9 ms`** | `10.64 ms` | **`6.55 ms`** |
| `C=32` (`64`) | `1,814.1 ms` | **`583.4 ms`** | `13.10 ms` | **`8.05 ms`** |
| `C=48` (`96`) | `1,960.2 ms` | **`682.2 ms`** | `24.66 ms` | **`10.36 ms`** |
| `C=64` (`128`) | `3,016.9 ms` | **`1,050.4 ms`** | `26.03 ms` | **`11.18 ms`** |

Under strict KL-passing BF16 prefill attention (`--dsa-prefill-backend flashmla_sparse`), `+PR5` keeps the same `2.24 ms` median TPOT at `C=1`, and reaches `804.1 ms` median TTFT at `C=32` (`2.26×` faster than Stock) and `1,401.9 ms` at `C=64` (`2.15×` faster). DSpark mean accept length remained steady at **`3.74–3.85`** across all arms and concurrencies.

---

## Benchmark Suite 2: Real Coding Traces (`agentx-harness`, `256k`)

**Benchmarking strategy & duration caveat:** We evaluated `Stock` vs `+PR5` (running `PR #5`'s default `flashmla_sparse_q8` prefill backend) on `agentx-harness==1.0.14` using the default SemiAnalysis long-running coding traces (`semianalysis_cc_traces_weka_062126_256k`, real unsimulated `DSpark`, `0` errors across all runs). To keep `8× H200` GPU experiment cost bounded across 6 concurrencies × 2 arms, we used **`--benchmark-duration 300`** (`5 min/rung`) instead of `agentx-harness`'s `900s` scenario minimum (`1,800s` official default); this makes individual rungs noisier (`n=1`, notably at `C=8` below). Both `Stock` and `+PR5` ran with identical Host HiCache (`--enable-hierarchical-cache --hicache-size 140 --hicache-write-policy write_back`), because pure GPU HBM (`475k` KV tokens) saturated and collapsed by `C=32` (`15.4%` cache hit, `2.11 out/GPU`, `59.7s` median TTFT on Stock).

![AgentX-256k Throughput and Interactivity by Concurrency (Paired Bars)](https://github.com/PierreNowak/sglang-mistral-large-4-h200/blob/ml4-h200-sm90-all-prs/docs/ml4_h200_sm90/assets/agentx_pareto_and_concurrency.svg?raw=true)

*Note on `300s` noise & single-node limit: each `n=1` rung samples different requests over `300s` (+ `60s` aiperf grace drain), so values do not move monotonically with `C` (e.g., `+PR5` interactivity `C=16 > C=1`; treat `<~10%` deltas as noise). `C=1..32` is the recommended single-node range (`1.755×` out/GPU, `1.788×` p50 interactivity); at `C=48–64` requests queue for GPU KV capacity (`437k` HBM) and fill the `140 GB/rank` L2 pool.*

### Table 2A — Throughput & Interactivity (`out tok/s/GPU`, `p50 tok/s/user`)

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

### Table 2B — Median TTFT, Server-Side Prefix Cache Hit (`ss_hit`), & Valid Requests

| C | Stock TTFT | +PR5 TTFT | Stock Hit | +PR5 Hit | Reqs (S / +PR5) |
|---|---:|---:|---:|---:|---:|
| `C=1` | `427.8 ms` | **`286.7 ms`** | `94.3%` | **`95.5%`** | `68` / **`76`** |
| `C=8`\* | `1,093.0 ms` | **`356.6 ms`** | **`97.0%`** | `94.6%` | `9`\* / **`34`** |
| `C=16` | **`447.4 ms`** | `532.5 ms` | `91.4%` | **`92.2%`** | `38` / **`43`** |
| `C=32` | `17.21 s` | **`3.69 s`** (`4.66×`) | `86.0%` | **`88.3%`** | `50` / **`74`** |
| `C=48` | `93.65 s` | **`28.64 s`** | `57.2%` | **`79.0%`** | `41` / **`98`** |
| `C=64` | `114.63 s` | **`48.08 s`** | `47.3%` | **`59.7%`** | `32` / **`81`** |

DSpark accept length tracked closely across all concurrencies (`2.45–3.23` Stock vs `2.47–2.92` `+PR5`). \*At `C=8`, the `300s` Stock run sampled `9` unusually long output requests (`avg ~5,483` output tokens/req), inflating Stock's raw `out/GPU` relative to `C=16` (`38` requests); `+PR5` (`34` requests) still beat Stock by `1.38×` throughput, `1.70×` interactivity, and `3.07×` median TTFT.

---

## Accuracy, Numerics & Exactness

### 1. Strict `llm-parity-kl --require-decode-tf` (BF16 Prefill PASS vs `PR #5` Default FP8 Prefill)

(`decode-TF` = teacher-forced decode; `JSD` = Jensen–Shannon divergence; `tvd` = total variation distance.)

**What passes cleanly:** Running the full 5-PR stack with BF16 prefill attention (`--dsa-prefill-backend flashmla_sparse`, preserving Stock's BF16 attention precision across all 5 PRs) **passes both Text and Multimodal `llm-parity-kl` gates with `0` failures**, matching Stock's run-to-run noise floor while retaining **`1.847×`** serving throughput.

**Why we also tested Multimodal (`prompts-mm`):** `Mistral-Large-4` is a natively multimodal model with a bundled Pixtral vision encoder. `prompts-mm` is `llm-parity-kl`'s built-in image+text prompt suite; testing it verifies that our SM90 MoE, attention, NVLS communication, and runtime hook changes do not disturb vision-encoder embeddings, image-token prefill, or multimodal decode logits.

**`PR #5` default (`flashmla_sparse_q8`) and its 5 strict KL-gate failures:** On Blackwell (`B300`, `GB300`) and Vera Rubin, SGLang's official Mistral-Large-4 recipes default to FP8 attention + `fp8_e4m3` KV cache, so parity checks compare FP8 vs FP8. On Hopper (`SM90`), Stock defaults to BF16 (`flashmla_sparse`), while SGLang also ships an SM90-only FP8 sparse prefill backend (`flashmla_sparse_q8`, documented as an optional H200 pairing in SGLang's `GLM-5.3-Flash` recipe to leverage Hopper's 2× FP8 Tensor Core throughput on a BF16 KV cache). `PR #5` currently defaults `dsa_prefill_backend="flashmla_sparse_q8"` (`mistral_large_4_hook.py:131`), adding **`+3.5%` geomean serving throughput** (`1.847× → 1.912×`: `+3.4%` at `C=16`, `-0.15%` at `C=32`, `+7.3%` at `C=48`, `+7.1%` at `C=64`) and up to **`-27%` `C=32` TTFT** (`804.1 → 583.4 ms`), with `gsm8k` (`n=1319`) and `T=1.0` DSpark exactness both passing on this default. However, comparing FP8 prefill against H200's BF16 Stock reference on `llm-parity-kl --require-decode-tf` — combined with Hopper FP8 WGMMA's shorter internal accumulation precision compared to Blackwell `tcgen05` — **fails 5 checks across the two gates**:
- **Text (`gate_text.json`, 2 failures):** `decode_tf fwd_median` `0.00966 > 0.00939` (`+0.00027`) and `prefill top1_diff` `14.18% > 13.24%` (`+0.94 pp`).
- **Multimodal (`gate_mm.json`, 3 failures):** `decode_tf fwd_mean` `0.01205 > 0.01194` (`+0.00011`), `prefill fwd_mean` `0.01269 > 0.01098` (`+0.00171`), and `decode_tf fwd_p99` `0.14179 > 0.14036` (`+0.00143`).

Adding `--dsa-prefill-backend flashmla_sparse` reverts prefill attention to BF16 (`0` failures on both gates; a 1-line change at `mistral_large_4_hook.py:131` if maintainers prefer BF16 as the default).

#### Text (`THUDM/LongBench-v2`, 16 prompts)

| Arm (vs `main`) | Prefill (med / top1) | Decode-TF med | Decode-TF (JSD / top1) | Verdict |
|---|---:|---:|---:|---|
| `main_r2` (floor) | `0.00505` / `11.74%` | `0.00439` | `0.02201` / `9.47%` | Noise floor |
| **`+PR5` BF16 attn** | **`0.00523` / `11.70%`** | **`0.00503`** | **`0.02186` / `8.50%`** | **PASS (`0` fail)** |
| `+PR5` Default (Q8KV8) | `0.00983` / `14.18%` | `0.00966` | `0.02941` / `9.77%` | FAIL (`2` checks) |

#### Multimodal (`prompts-mm`, 8 image+text prompts)

| Arm (vs `main`) | Prefill (mean / JSD) | Decode-TF mean | Decode-TF (JSD / top1) | Verdict |
|---|---:|---:|---:|---|
| `main_r2` (floor) | `0.00598` / `0.00147` | `0.00694` | `0.00169` / `3.12%` | Noise floor |
| **`+PR5` BF16 attn** | **`0.00659` / `0.00162`** | **`0.00676`** | **`0.00161` / `2.93%`** | **PASS (`0` fail)** |
| `+PR5` Default (Q8KV8) | `0.01269` / `0.00308` | `0.01205` | `0.00295` / `4.49%` | FAIL (`3` checks) |

### 2. Paired `sgl-eval gsm8k` (`n=1319`, `T=1.0, top_p=0.95, reasoning_effort=low, seed=1, num_threads=64`)

Measured on `+PR5` default (`flashmla_sparse_q8`):

| Arm | Score (`n=1319`) | Err | Stop | Wall | Throughput |
|---|---:|---:|---:|---:|---:|
| Stock (`a9e4548768`) | **`96.59%`** | `0.00%` | **`100.00%`** | `159.3 s` | `1,533.7 tok/s` |
| **`+PR5` (Q8KV8 def)** | `96.06%` (`z=-0.72`) | `0.00%` | `99.92%` | **`90.3 s`** | **`3,031.5 tok/s`** (`1.98×`) |

### 3. `T=1.0` DSpark Exactness & Deterministic Safety

- **`T=1.0` DSpark Rejection-Sampling Exactness (`n=128`, measured on `+PR5` default `flashmla_sparse_q8`):** **`PASS`** (`passed_vs_ref=true`, `mean_tvd_t0=0.0`, `mean_tvd_high_entropy_t0=0.0651`, `mean_tvd_decode_t1=0.0468`, `max_abs_z_top1_decode_t1=1.77`, `min_exact_binom_p=0.0809`).
- **Deterministic Inference (`1× H200`):** `pytest test/registered/unit/batch_invariant_ops/test_sm90_ml4_deterministic_guards.py` — **`11/11 PASS`**, verifying that `--enable-deterministic-inference` and `--rl-on-policy-target` disable all 5 SM90 kill switches cleanly.

---

## Post-Benchmark Follow-Ups & Rejected / Experimental Ideas

The two experiments below were run **after** the frozen `PR #1`–`#5` stack and main AgentX sweep above; neither alters `PR #1`–`#5`.

### 1. Paired `C=32` HiCache Write-Policy Check (`write_through` vs `write_back`)

Our main 6-rung AgentX sweep above used `--hicache-write-policy write_back`. Because SGLang's default and the upstream DeepSeek-V4 H200 recipe use `--hicache-write-policy write_through`, we ran a single paired same-node check at `C=32` on `+PR5` default (`flashmla_sparse_q8`, `--hicache-size 140`, `300s`, `/flush_cache` before each arm, `0` errors; `C=16` was not run) — this is a launch flag only and is not part of `PR #1`–`#5`. To exclude `60s` grace-period skew, primary metrics are reconstructed strictly over **requests finished by `t ≤ 300s`** from `profile_export.jsonl` (`n=1`):

| Metric (`C=32`, `t ≤ 300s`) | `write_through` | `write_back` | Delta (`WT vs WB`) |
| :--- | :---: | :---: | :---: |
| Finished Reqs (`t ≤ 300s`) | `54` | **`60`** | `-10.0%` |
| Output Throughput (`tok/s/GPU`) | `26.68` | **`27.76`** | `-3.9%` |
| Prefix Cache Hit (`t ≤ 300s`) | `83.47%` | **`83.58%`** | `-0.12 pp` |
| Interactivity `p50` (`tok/s/user`) | **`206.18`** | `181.07` | **`+13.9%`** |
| Interactivity `avg` (`tok/s/user`) | **`204.78`** | `176.48` | **`+16.0%`** |
| `ITL` `p50` / `avg` (`ms`) | **`4.84` / `5.62`** | `5.51` / `6.95` | **`-12.1%` / `-19.1%`** |
| `TTFT` `p50` / `avg` (`ms`) | **`4,772` / `11,835`** | `6,370` / `12,668` | **`-25.1%` / `-6.6%`** |
| `E2E` Latency `p50` (`ms`) | **`8,537`** | `10,212` | **`-16.4%`** |

Per-rank Prometheus counters showed `write_through` transferred `34.1%` fewer backup bytes (`795.7 GB` in `30.37 s` vs `1,207.8 GB` in `44.09 s`) and had a higher device-cache hit share (`2.73M` device / `4.99M` host vs `2.04M` / `6.31M`); note (`n=1` caveat) that mean DSpark accept length was also slightly higher (`2.87` vs `2.76`, `+4.0%`). Full `aiperf` output throughput (including grace drain) was `36.18` (`WT`) vs `38.69 out/GPU` (`WB`, `-6.5%`), alongside `-3.9%` on `t ≤ 300s` (`54` vs `60` finished requests). On this single-point `C=32` check, `write_through` traded `-3.9%` to `-6.5%` lower throughput for `+13.9%` `p50` interactivity and `-25.1%` median TTFT.

### 2. Experimental L3 Storage Path: `HiCacheFastFile` Rank-Aware Sidecars ([PR #7](https://github.com/PierreNowak/sglang-mistral-large-4-h200/pull/7))

- **Status:** **Experimental — not pursued further on single-node `tmpfs` RAM, and not yet benchmarked on dedicated NVMe RAID0** (kept separately on branch `pr6-hicache-fastfile-rank-sidecars`; `PR #1`–`#5` are untouched).
- **Motivation:** At `C=48/64`, replicated L2 Host HiCache fills the `140 GB/rank` (`1.69M`-token) L2 pool (`8 × 140 GB = 1.12 TB` fits inside `1.54 TiB` (`1,574 GiB`) host RAM, while GPU HBM's `437k`-token pool also caps active running requests to `~2–3` with `~8–12` waiting). Inspired by multi-tier KV caching (e.g., DeepSeek's storage-backed KV tier and external stores like Mooncake), we explored whether deduplicating MLA KV across `TP8` via `HiCacheFastFile` could extend capacity past `C=32`.
- **What we found:** Stock `HiCacheFastFile` currently guards against this combination (`ValueError` in `_check_side_pool`) because DSpark's 3-layer MHA draft pool is TP-sharded alongside replicated MLA KV + indexer. `PR #7` adds support via Rank-0 single-owner coordinated 10-file tuple eviction (`84` CPU unit tests + `51` subtests PASS, plus a live `direct_io=True` 520-file smoke check). On `Mistral-Large-4 + DSpark`, the 8 TP-sharded draft sidecars take `6.00 MiB/page` (`52.6%` of total `11.42 MiB/page`, `~183 KiB/token`), capping per-page deduplication at `4.32×`. On single-node `tmpfs` RAM, carving out L3 competes with SGLang's `host_pool > device_pool` requirement, so we kept standard pinned L2 Host HiCache for single-node DRAM. However, on a server with **dedicated local NVMe RAID0** (unmeasured hardware-spec estimate: `15–30 TB`, `20–50 GB/s`), `11.42 MiB/page` (`~183 KiB/tok`) fits **`~5.88M` tokens/TiB** (`~5.35M/TB`), and in our `C=64` log (`~25.3k in/s` with `~40%` misses), covering `~10k tok/s` of L2 misses requires **`~1.85 GB/s`** of read throughput — making a real NVMe benchmark of `PR #7` with L2 `host > device` a realistic next test.

---

## Conclusions & Next Steps

1. **Summary of findings:** On `8× NVIDIA H200` (`SM90`, `TP8`), the 5-PR stack (`PR #1`–`#5`) measured **`1.847×`** 6-point geomean serving throughput (`ISL=1024, OSL=512`, `C=1..64`) under strict KL-passing BF16 prefill attention (**`1.912×`** with `PR #5`'s default FP8 `flashmla_sparse_q8` prefill), **`1.755×`** `out/GPU` and **`1.788×`** `p50` interactivity across the recommended `C=1..32` range on `300s` `agentx-harness` `256k` coding traces (**`2.163×`** `out/GPU` / **`1.872×`** `p50` across all 6 rungs `C=1..64`, measured on `PR #5` default `flashmla_sparse_q8` with `140 GB/rank` L2 Host HiCache), **`96.06% vs 96.59%`** on `gsm8k` (`n=1319`, `PR #5` default), **`PASS`** on `T=1.0` DSpark exactness (`PR #5` default), and **`11/11`** deterministic-inference guards.
2. **Current single-node operating limit (`C ≤ 32`):** Even though `+PR5` outperforms Stock by `3.28×`/`3.30×` at `C=48`/`C=64`, **we cannot recommend `C=48` or `C=64` on a single `8× H200` (`1.54 TiB` RAM) node today** for `256k` agentic traces: absolute throughput drops sharply below the `C=32` peak (`41.56 → 26.90 → 19.33 out/GPU`, cache hit `88.3% → 79.0% → 59.7%`, median TTFT `3.69s → 28.6s → 48.1s`) once the `140 GB/rank` L2 HiCache pool fills and GPU HBM (`437k` tokens) throttles active concurrency. Today's healthy single-node sweet spot is **`C ≤ 32`** with standard pinned L2 Host HiCache (`--enable-hierarchical-cache --hicache-size 140`).
3. **Current state of `PR #1`–`#5` vs official Blackwell (`SM100`) / Vera Rubin defaults:**
   - Official SGLang recipes for `Mistral-Large-4-1T-A52B-NVFP4` on Blackwell (`B300`, `GB300` / `SM100`) and Vera Rubin already run lower precision than Stock Hopper (`SM90`) across all three largest blocks: **MoE in `W4A4`** (vs `W4A16` H200), **KV cache in `fp8_e4m3`** (vs `BF16` H200), and **DSA prefill + decode attention in `FP8`** (vs `BF16` H200).
   - In our current stack (`PR #1`–`#5`), the **first FP8 step is already taken on prefill attention** (`flashmla_sparse_q8`, `PR #5`'s default — used for `1.912×` serving, `2.163×` AgentX, `96.06%` GSM8K, and `T=1.0` exactness, reversible via `--dsa-prefill-backend flashmla_sparse` to revert to 100% BF16 at `1.847×` with `0` KL-gate failures). The other two blocks (**`W4A16` MoE** + **`BF16` KV cache & decode**) remain aligned with Stock H200.
4. **Modular upstream structure:** Each mechanism is isolated in its own PR (`PR #1`–`#5`), with a CPU-tested FlashInfer split draft ([`PR #6`](https://github.com/PierreNowak/sglang-mistral-large-4-h200/pull/6) + [`flashinfer-sm90-nvfp4-moe#1`](https://github.com/PierreNowak/flashinfer-sm90-nvfp4-moe/pull/1)) so reviewers can evaluate or cherry-pick individual pieces without taking vendored CUDA.
5. **Next steps worth exploring** (if shifting from a strict KL gate against Stock H200 BF16 to Blackwell-style end-to-end quality validation on `GSM8K`, `LongBench-v2`, long-context `RULER`, and `prompts-mm`):
   - **Full-duration `agentx-harness` rerun (`900–1,800s`):** Re-run the stack at `agentx-harness`'s `900s` valid minimum / `1,800s` official default across `C=1..32` plus repeated `write_through` vs `write_back` runs to replace our budget-constrained `300s` sweep with higher-confidence steady-state numbers.
   - **FP8 KV cache (`fp8_e4m3`) + porting `PR #2` (`union-4` verify) to FP8 KV (lever #1):** Delivers `~1.8×` VRAM + L2 host capacity (most direct path to unlock `C=48` on 1 node), **eliminates the on-the-fly BF16→FP8 cast inside our existing `flashmla_sparse_q8` prefill**, and validates the H200 FP8 KV path (currently marked *"not yet verified"* in SGLang). *(Requires adapting `PR #2`'s verify kernel and running a full new accuracy + benchmark pass.)*
   - **W4A8 (`FP8-WGMMA`) MoE prefill:** Uses FP8 activations (higher activation precision than Blackwell's official `W4A4`), ideally via a mature WGMMA backend (e.g., `sglang#55587` Humming or SM90 MegaMoE) in direct synergy with `PR #3`'s fused `AR+AddRMSNorm+FP8`.
   - **LayerNorm Sequence Parallel (`--enable-layernorm-sp`) in prefill:** Reuses the upstream MLA/DSA foundation already merged in `a9e4548768` (`kimi-k3` `#51520`/`#51656`, `glm5_next` `#50906`) and vision isolation (`#53890` for Pixtral) — especially relevant if re-evaluating `TP8+EP8` in prefill.
   - **Dedicated local NVMe RAID0 benchmark of `PR #7` (`HiCacheFastFile`, `direct_io=True`)** (orthogonal to FP8 KV) and **multi-node scale-out** (DP or Prefill-Decode disaggregation) for sustained `C ≥ 48–64`.
