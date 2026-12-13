<!-- Target repository: PierreNowak/sglang-mistral-large-4-h200 -->
<!-- Base branch: pr5-ml4-dspark-runtime-defaults | Head branch: pr6-hicache-fastfile-rank-sidecars -->
<!-- Title: [Experimental] [HiCache] Support rank-sharded MHA/Mamba sidecars in HiCacheFile and HiCacheFastFile for MLA TP>1 -->

> **GitHub PR #7 (`pr6-hicache-fastfile-rank-sidecars`) — Experimental: Intended for External NVMe / Shared POSIX L3 (Not Pursued on Single-Node `tmpfs` RAM)**
>
> This file documents **GitHub PR #7** (branch `pr6-hicache-fastfile-rank-sidecars`), stacked separately on `pr5-ml4-dspark-runtime-defaults` (`PR #1`–`#5` are untouched). It adds support for rank-sharded MHA/Mamba sidecars in `HiCacheFile` / `HiCacheFastFile` under MLA `TP > 1`. We did not pursue it further on single-node `tmpfs` RAM due to host-memory constraints, and have **not yet benchmarked it on dedicated local NVMe RAID0** — where its deduplication and `direct_io=True` design are actually intended to operate.

---

## Motivation & Context

### Why We Explored This
On `agentx-harness 256k` coding traces with our `8× H200` (`1.54 TiB` / `1,574 GiB` host RAM) stack, standard L2 Host HiCache (`140 GB/rank`, `1.69M`-token pool) performs well up to **`C=32`** (`41.56 out/GPU`, `88.3%` cache hit, `3.69s` median TTFT), then **degrades sharply at `C=48` and `C=64`** (`26.90` and `19.33 out/GPU`; cache hit drops to `79.0%` and `59.7%`; median TTFT spikes to `28.6s` and `48.1s`) because replicated MLA KV fills the `140 GB/rank` (`1.69M`-token) L2 HiCache pool (`8 × 140 GB = 1.12 TB` fits inside `1.54 TiB` host RAM, while GPU HBM's `437k`-token pool also caps active running requests to `~2–3` with `~8–12` waiting).

### How DeepSeek Does It in SGLang (vs Our Experiment)
- In upstream SGLang, the **DeepSeek-V4 + DSpark `8× H200` `TP8`** recipe uses **pinned L2 Host HiCache alone** (`--enable-hierarchical-cache --hicache-io-backend kernel --hicache-ratio 6 --hicache-write-policy write_through`) on a single node, rather than a local L3 file cache. Multi-tier L3 storage (NVMe / shared POSIX / external KV stores like Mooncake) is meant for deployments with multi-TB external storage outside host DRAM.
- We wanted to test whether deduplicating MLA KV across `TP8` via SGLang's `HiCacheFastFile` L3 backend could extend capacity past `C=32` on a single node. Stock SGLang currently rejects this combination by design (`ValueError` in `HiCacheFastFile._check_side_pool()`) because rank-sharded sidecars (`MHATokenToKVPoolHost` for DSpark's 3-layer draft, or `PoolName.MAMBA`) alongside rank-replicated MLA KV at `TP > 1` are not yet supported, and `HiCacheFile` leaves `rank_keyed_mha_drafts = False`.

### Single-Node `tmpfs` Limits vs Dedicated NVMe L3 Potential
Even with rank-sharded sidecar support added, per-page L3 storage on `Mistral-Large-4 + DSpark` (`TP8`) breaks down as:

| Pool | Storage Mode | Size / Page | Share |
|---|---|---:|---:|
| `PoolName.KV` (MLA) | Shared (`TP0` only) | `5.06 MiB` | `44.3%` |
| `PoolName.INDEXER` | Shared (`TP0` only) | `363 KiB` | `3.1%` |
| `PoolName.DRAFT` (3-layer MHA) | TP-sharded (`768 KiB × 8`) | `6.00 MiB` | **`52.6%`** |
| **Total per page** | **10 files / page** | **`11.42 MiB`** | **`4.32×` max dedup** |

- **Why single-node `tmpfs` RAM is compromised:** Because DSpark's 3-layer MHA draft is TP-sharded (`52.6%`), per-page deduplication caps at **`4.32×`**. Carving a `tmpfs` L3 out of the same `1.54 TiB` (`1,574 GiB`) host RAM shrinks the pinned L2 pool and conflicts with SGLang's documented `host_pool > device_pool` requirement, leaving `C=48/64` constrained on RAM alone.
- **Where this PR makes sense (proposed next test):** On a node equipped with a dedicated **local NVMe RAID0** (unmeasured hardware-spec estimate: `15–30 TB`, `20–50 GB/s` sequential/parallel under `direct_io=True` — not a measured figure) or a shared POSIX / Mooncake-style tier, `11.42 MiB/page` (`~183 KiB/token`) fits **`~5.88M` tokens per TiB** (`~5.35M/TB`) without competing with pinned L2 RAM (`--hicache-size 120..140` or `--hicache-ratio ≥ 2`). In our `C=64` log (`~25.3k in/s` with `~40%` misses), covering `~10k tok/s` of L2 misses requires **`~1.85 GB/s`** of NVMe read throughput — well below NVMe RAID0 hardware-spec bandwidth, though real end-to-end I/O prefetch latency at `C=48/64` remains to be measured on NVMe hardware. Note that this L3 support is also orthogonal to FP8 KV cache (which reduces KV size further while keeping the same rank-sharded DSpark sidecars).

---

## Technical Modifications

Branch `pr6-hicache-fastfile-rank-sidecars` (`4 files, +1,163/-88`, including `+697/-23` lines of CPU unit tests):

- **`python/sglang/srt/mem_cache/hicache_storage.py` (`+48/-2`):**
  - Enabled `rank_keyed_mha_drafts = True` on `HiCacheFile` (inherited by `HiCacheFastFile`), matching `KVCRStore`, and routed rank-sharded pools (`PoolName.MAMBA`, `MHATokenToKVPoolHost` `DRAFT`/`DRAFT_SWA`) to per-rank `tp_config_suffix` (`_{model_name}_{tp_rank}_{tp_size}{shard_suffix}`) while keeping replicated MLA `KV`/`INDEXER` on `TP0`.
- **`python/sglang/srt/mem_cache/storage/fast_file/fast_file_store.py` (`+31/-15`):**
  - Removed the `ValueError` blocking `MHATokenToKVPoolHost` and `PoolName.MAMBA` sidecars under rank-replicated KV at `TP > 1`, preserving `TP0` as the single storage eviction owner and passing peer `rank_suffixes` to `LRUFileEvictor`.
- **`python/sglang/srt/mem_cache/storage/fast_file/lru_file_evictor.py` (`+387/-48`):**
  - **Rank-0 single-owner coordinated 10-file tuple eviction (zero IPC):** `TP1..TP7` skip LRU/statvfs bookkeeping and write rank-local `.draft` files without refusals, while `TP0` accounts `value_bytes * tp_size` for sharded sidecars, refreshes full page tuples on `touch()`, and atomically unlinks all 10 files (`KV`, `indexer`, `draft` `0..7`) of a victim page together under `max_size`, `min_free_space`, and `_preevict_loop`.
  - Backward-compatible for non-MLA models (`is_rank_replicated=False`) and direct `LRUFileEvictor` callers.
- **`test/registered/unit/mem_cache/test_hicache_fast_file_unit.py` (`+697/-23`):**
  - Added 8-rank (`tp_size=8`) 10-file tuple tests covering `should_backup` election, `page_first` (`direct_io=True`) and `layer_first` round-trips, `batch_exists_v2`, `max_size`/`min_free_space` coordinated eviction, startup scan, and cross-rank `clear()`.

---

## Verification

- **CPU Unit Suite (`84` tests + `51` subtests, `0` failures):**
  - `pytest test/registered/unit/mem_cache/test_hicache_fast_file_unit.py test/registered/unit/mem_cache/test_hicache_file_storage_path_unit.py test/registered/unit/mem_cache/test_hicache_storage_format_tag.py test/registered/unit/mem_cache/test_hicache_unified_file_chunks.py`: **`53 passed, 36 subtests passed`**.
  - `pytest test/registered/unit/mem_cache/test_hicache_file_lru_unit.py -k "not test_sparse_checkpoint_intersection_and_cancelled_rank"`: **`31 passed, 15 subtests passed`** (`test_sparse_checkpoint_intersection_and_cancelled_rank` was skipped in this CPU-only run because it exercises multi-rank `HybridCacheController` `torch.distributed` sync).
  - `uvx ruff check --select F401,F821,F823,E9`: **`All checks passed!`**.
- **Live `8× H200` `direct_io=True` Persistence Smoke:**
  - All 8 TP ranks booted cleanly with `HiCacheFastFile` (`layout=page_first`, `direct_io=True`), `TP0` sole evictor and `TP1..TP7` skipping LRU bookkeeping.
  - 2-request prefix write-through & restore smoke: **`PASS`** (`3,264/3,322` cached tokens, exact **`520` files** = `52 pages × (1 KV + 1 indexer + 8 draft shards)`).
