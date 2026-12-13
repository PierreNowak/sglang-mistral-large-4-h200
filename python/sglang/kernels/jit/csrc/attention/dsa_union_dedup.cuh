// 1-pass SMEM open-addressed hash table union-dedup for DeepSeek Sparse Attention (DSA).
//
// Replaces torch.sort + Triton binary-search _union_dedup_kernel with a single
// CTA-per-group CUDA kernel using an open-addressed hash table in shared memory:
//   - keys[kHashCap] (uint32_t, EMPTY = 0xFFFFFFFFu)
//   - packed_masks[kHashCap / 4] (uint32_t, 4 x uint8_t per word, updated via atomicOr)
// For G=4, K=2048 -> kHashCap=16384 -> 64 KB + 16 KB = 80 KB SMEM (2 CTAs/SM on H200).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace dsa_union_dedup_detail {

constexpr uint32_t ctz_pow2(uint32_t x) {
  uint32_t n = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++n;
  }
  return n;
}

}  // namespace dsa_union_dedup_detail

template <uint32_t kG, uint32_t kHashCap, uint32_t kBlockThreads, typename UbitsT = int32_t>
__global__ void __launch_bounds__(kBlockThreads) dsa_union_dedup_kernel(
    const int32_t* __restrict__ indices,
    int32_t* __restrict__ uidx,
    UbitsT* __restrict__ ubits,
    int32_t* __restrict__ ulen,
    const int64_t T,
    const uint32_t K) {
  static_assert(kG >= 2 && kG <= 8, "kG must be in [2, 8] for byte-packed ownership masks");
  static_assert((kHashCap & (kHashCap - 1u)) == 0u && kHashCap >= 512u, "kHashCap must be a power of 2 >= 512");
  static_assert(kBlockThreads >= 32u && (kBlockThreads % 32u) == 0u, "kBlockThreads must be a multiple of 32");
  static_assert((kHashCap % kBlockThreads) == 0u, "kHashCap must be divisible by kBlockThreads");

  constexpr uint32_t kEmpty = 0xffffffffu;
  constexpr uint32_t kHashMask = kHashCap - 1u;
  constexpr uint32_t kHashLog2 = dsa_union_dedup_detail::ctz_pow2(kHashCap);

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* keys = reinterpret_cast<uint32_t*>(smem_raw);  // [kHashCap]
  uint32_t* packed_masks = keys + kHashCap;                // [kHashCap / 4]
  __shared__ uint32_t s_out_count;

  const uint32_t tid = threadIdx.x;

  // Phase 0: vectorized SMEM initialization.
  const uint4 empty4 = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
#pragma unroll
  for (uint32_t i = tid; i < kHashCap / 4u; i += kBlockThreads) {
    reinterpret_cast<uint4*>(keys)[i] = empty4;
  }
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t i = tid; i < kHashCap / 16u; i += kBlockThreads) {
    reinterpret_cast<uint4*>(packed_masks)[i] = zero4;
  }
  if (tid == 0u) {
    s_out_count = 0u;
  }
  __syncthreads();

  // Phase 1: hash insert + per-token ownership bitmask OR.
  // Because keys[slot] is write-once (kEmpty -> key) during Phase 1, a plain
  // volatile SMEM load resolves already-present keys and occupied collisions
  // without issuing atomicCAS.
  volatile uint32_t* vkeys = keys;
  auto insert_key = [&](const int32_t val, const uint32_t tok_bit) {
    if (val < 0) return;
    const uint32_t key = static_cast<uint32_t>(val);
    uint32_t slot = ((key ^ (key >> 16)) * 2654435761u) >> (32u - kHashLog2);
    while (true) {
      const uint32_t cur = vkeys[slot];
      if (cur == key) {
        break;
      }
      if (cur == kEmpty) {
        const uint32_t old = atomicCAS(&keys[slot], kEmpty, key);
        if (old == kEmpty || old == key) {
          break;
        }
      }
      slot = (slot + 1u) & kHashMask;
    }
    atomicOr(&packed_masks[slot >> 2], tok_bit << ((slot & 3u) << 3));
  };

  const uint32_t g = blockIdx.x;
  const int64_t g_tok_base = static_cast<int64_t>(g) * kG;
#pragma unroll
  for (uint32_t tok = 0u; tok < kG; ++tok) {
    const int64_t t = g_tok_base + tok;
    if (t >= T) break;
    const int32_t* row_ptr = indices + t * K;
    const uint32_t tok_bit = 1u << tok;
    if (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
      const uint32_t k4 = K >> 2;
      for (uint32_t idx = tid; idx < k4; idx += kBlockThreads) {
        const int4 v = __ldg(reinterpret_cast<const int4*>(row_ptr) + idx);
        insert_key(v.x, tok_bit);
        insert_key(v.y, tok_bit);
        insert_key(v.z, tok_bit);
        insert_key(v.w, tok_bit);
      }
    } else {
      for (uint32_t idx = tid; idx < K; idx += kBlockThreads) {
        insert_key(__ldg(row_ptr + idx), tok_bit);
      }
    }
  }
  __syncthreads();

  // Phase 2: warp-ballot compaction into uidx[g, 0..ulen-1] and ubits[g, 0..ulen-1].
  const int64_t out_row_offset = static_cast<int64_t>(g) * (static_cast<int64_t>(kG) * K);
  int32_t* uidx_row = uidx + out_row_offset;
  UbitsT* ubits_row = ubits + out_row_offset;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  for (uint32_t slot = tid; slot < kHashCap; slot += kBlockThreads) {
    const uint32_t key = keys[slot];
    const bool occupied = (key != kEmpty);
    const uint32_t ballot = __ballot_sync(0xffffffffu, occupied);
    if (ballot != 0u) {
      uint32_t warp_base = 0u;
      if (lane == 0u) {
        warp_base = atomicAdd(&s_out_count, static_cast<uint32_t>(__popc(ballot)));
      }
      warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
      if (occupied) {
        const uint32_t out_pos = warp_base + static_cast<uint32_t>(__popc(ballot & lane_mask_lt));
        const uint32_t word = packed_masks[slot >> 2];
        const uint32_t bits = (word >> ((slot & 3u) << 3)) & 0xffu;
        uidx_row[out_pos] = static_cast<int32_t>(key);
        ubits_row[out_pos] = static_cast<UbitsT>(bits);
      }
    }
  }
  __syncthreads();

  if (tid == 0u) {
    ulen[g] = static_cast<int32_t>(s_out_count);
  }
}

template <uint32_t kG, uint32_t kHashCap, uint32_t kBlockThreads = 512u, typename UbitsT = int32_t>
struct DsaUnionDedupKernel {
  static constexpr auto kernel = dsa_union_dedup_kernel<kG, kHashCap, kBlockThreads, UbitsT>;
  static constexpr size_t kSmemBytes =
      static_cast<size_t>(kHashCap) * sizeof(uint32_t) + static_cast<size_t>(kHashCap / 4u) * sizeof(uint32_t);

  static void run(
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView uidx,
      const tvm::ffi::TensorView ubits,
      const tvm::ffi::TensorView ulen) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto T = SymbolicSize{"T"};
    auto K = SymbolicSize{"K"};
    auto NG = SymbolicSize{"NG"};
    auto GK = SymbolicSize{"GK"};

    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({NG, GK}).with_dtype<int32_t>().with_device(device).verify(uidx);
    TensorMatcher({NG, GK}).with_dtype<UbitsT>().with_device(device).verify(ubits);
    TensorMatcher({NG}).with_dtype<int32_t>().with_device(device).verify(ulen);

    const int64_t t = T.unwrap();
    const int64_t k = K.unwrap();
    const int64_t ng = NG.unwrap();
    const int64_t gk = GK.unwrap();
    CHECK_HOST(k >= 1) << "K must be >= 1, got " << k;
    CHECK_HOST(gk == static_cast<int64_t>(kG) * k) << "uidx/ubits width must equal G * K";
    CHECK_HOST(ng == (t + static_cast<int64_t>(kG) - 1) / static_cast<int64_t>(kG))
        << "NG must equal ceil(T / G), got " << ng << " for T=" << t << ", G=" << kG;
    CHECK_HOST(gk * 2 <= static_cast<int64_t>(kHashCap))
        << "G * K (" << gk << ") exceeds half of kHashCap (" << kHashCap << ")";

    if (ng == 0) {
      return;
    }

    if constexpr (kSmemBytes > 48 * 1024) {
      runtime::set_max_dynamic_smem_per_device<dsa_union_dedup_kernel<kG, kHashCap, kBlockThreads, UbitsT>>(
          device.unwrap(), kSmemBytes);
    }

    LaunchKernel(static_cast<uint32_t>(ng), kBlockThreads, device.unwrap(), kSmemBytes)(
        kernel,
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<int32_t*>(uidx.data_ptr()),
        static_cast<UbitsT*>(ubits.data_ptr()),
        static_cast<int32_t*>(ulen.data_ptr()),
        t,
        static_cast<uint32_t>(k));
  }
};

// Direct-indexed SMEM bitmask union-dedup for bounded KV sequence lengths (num_kv_tokens <= kMaxKv).
// Uses 1 byte per KV slot (packed as uint32_t for atomicOr), eliminating hashing, atomicCAS,
// and linear probing, increasing SM occupancy (16-32 KB SMEM -> 7-8 CTAs/SM vs 1 CTA/SM at 164 KB),
// and emitting uidx strictly sorted in ascending KV order for better attention L2/DRAM locality.
template <uint32_t kG, uint32_t kMaxKv, uint32_t kBlockThreads, typename UbitsT = int32_t>
__global__ void __launch_bounds__(kBlockThreads) dsa_union_dedup_bitmask_kernel(
    const int32_t* __restrict__ indices,
    int32_t* __restrict__ uidx,
    UbitsT* __restrict__ ubits,
    int32_t* __restrict__ ulen,
    const int64_t T,
    const uint32_t K,
    const uint32_t num_kv_tokens) {
  static_assert(kG >= 2 && kG <= 8, "kG must be in [2, 8] for byte-packed ownership masks");
  static_assert(kMaxKv >= 1024u && (kMaxKv % 16u) == 0u, "kMaxKv must be a multiple of 16 >= 1024");
  static_assert(kBlockThreads == 256u || kBlockThreads == 512u, "kBlockThreads must be 256 or 512");

  constexpr uint32_t kNumWarps = kBlockThreads / 32u;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* packed_masks = reinterpret_cast<uint32_t*>(smem_raw);  // [kMaxKv / 4]
  __shared__ uint32_t s_warp_totals[kNumWarps];
  __shared__ uint32_t s_warp_offsets[kNumWarps];
  __shared__ uint32_t s_out_count;

  const uint32_t tid = threadIdx.x;

  // Phase 0: zero only the active [0, num_kv_tokens) SMEM prefix (16B vectorized).
  const uint32_t num_u4 = (num_kv_tokens + 15u) >> 4;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t i = tid; i < num_u4; i += kBlockThreads) {
    reinterpret_cast<uint4*>(packed_masks)[i] = zero4;
  }
  if (tid == 0u) {
    s_out_count = 0u;
  }
  __syncthreads();

  // Phase 1: direct-indexed atomicOr into byte-packed ownership masks.
  // Unsigned comparison rejects both negative sentinels (-1) and out-of-range (>= num_kv_tokens).
  auto mark_key = [&](const int32_t val, const uint32_t tok_bit) {
    const uint32_t u = static_cast<uint32_t>(val);
    if (u < num_kv_tokens) {
      atomicOr(&packed_masks[u >> 2], tok_bit << ((u & 3u) << 3));
    }
  };

  const uint32_t g = blockIdx.x;
  const int64_t g_tok_base = static_cast<int64_t>(g) * kG;
#pragma unroll
  for (uint32_t tok = 0u; tok < kG; ++tok) {
    const int64_t t = g_tok_base + tok;
    if (t >= T) break;
    const int32_t* row_ptr = indices + t * K;
    const uint32_t tok_bit = 1u << tok;
    if (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
      const uint32_t k4 = K >> 2;
      for (uint32_t idx = tid; idx < k4; idx += kBlockThreads) {
        const int4 v = __ldg(reinterpret_cast<const int4*>(row_ptr) + idx);
        mark_key(v.x, tok_bit);
        mark_key(v.y, tok_bit);
        mark_key(v.z, tok_bit);
        mark_key(v.w, tok_bit);
      }
    } else {
      for (uint32_t idx = tid; idx < K; idx += kBlockThreads) {
        mark_key(__ldg(row_ptr + idx), tok_bit);
      }
    }
  }
  __syncthreads();

  // Phase 2: strictly ascending deterministic compaction via 4-slot word scan + block prefix sum.
  // __syncthreads_or() skips completely empty 1024/2048-token chunks in a single hardware barrier.
  const uint32_t num_words = (num_kv_tokens + 3u) >> 2;
  const int64_t out_row_offset = static_cast<int64_t>(g) * (static_cast<int64_t>(kG) * K);
  int32_t* uidx_row = uidx + out_row_offset;
  UbitsT* ubits_row = ubits + out_row_offset;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  for (uint32_t chunk_base = 0u; chunk_base < num_words; chunk_base += kBlockThreads) {
    const uint32_t word_idx = chunk_base + tid;
    const uint32_t word = (word_idx < num_words) ? packed_masks[word_idx] : 0u;
    if (!__syncthreads_or(word != 0u)) {
      continue;
    }

    uint32_t c = 0u;
    if (word != 0u) {
      c = ((word & 0x000000ffu) != 0u) + ((word & 0x0000ff00u) != 0u) + ((word & 0x00ff0000u) != 0u) +
          ((word & 0xff000000u) != 0u);
    }

    // Warp-level inclusive scan
    uint32_t wscan = c;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, wscan, offset);
      if (lane >= static_cast<uint32_t>(offset)) {
        wscan += n;
      }
    }
    if (lane == 31u) {
      s_warp_totals[warp_id] = wscan;
    }
    __syncthreads();

    // Warp 0 scans per-warp totals and advances s_out_count
    if (warp_id == 0u) {
      const uint32_t wt = (lane < kNumWarps) ? s_warp_totals[lane] : 0u;
      uint32_t bscan = wt;
#pragma unroll
      for (int offset = 1; offset < static_cast<int>(kNumWarps); offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, bscan, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
          bscan += n;
        }
      }
      const uint32_t chunk_base_out = s_out_count;
      if (lane < kNumWarps) {
        s_warp_offsets[lane] = chunk_base_out + (bscan - wt);
      }
      if (lane == kNumWarps - 1u) {
        s_out_count = chunk_base_out + bscan;
      }
    }
    __syncthreads();

    if (word != 0u) {
      uint32_t pos = s_warp_offsets[warp_id] + (wscan - c);
      const uint32_t kv_base = word_idx << 2;
      const uint32_t b0 = word & 0xffu;
      const uint32_t b1 = (word >> 8) & 0xffu;
      const uint32_t b2 = (word >> 16) & 0xffu;
      const uint32_t b3 = (word >> 24) & 0xffu;
      if (b0 != 0u) {
        uidx_row[pos] = static_cast<int32_t>(kv_base);
        ubits_row[pos] = static_cast<UbitsT>(b0);
        ++pos;
      }
      if (b1 != 0u) {
        uidx_row[pos] = static_cast<int32_t>(kv_base + 1u);
        ubits_row[pos] = static_cast<UbitsT>(b1);
        ++pos;
      }
      if (b2 != 0u) {
        uidx_row[pos] = static_cast<int32_t>(kv_base + 2u);
        ubits_row[pos] = static_cast<UbitsT>(b2);
        ++pos;
      }
      if (b3 != 0u) {
        uidx_row[pos] = static_cast<int32_t>(kv_base + 3u);
        ubits_row[pos] = static_cast<UbitsT>(b3);
        ++pos;
      }
    }
  }

  if (tid == 0u) {
    ulen[g] = static_cast<int32_t>(s_out_count);
  }
}

template <uint32_t kG, uint32_t kMaxKv, uint32_t kBlockThreads, typename UbitsT = int32_t>
struct DsaUnionDedupBitmaskKernel {
  static constexpr auto kernel = dsa_union_dedup_bitmask_kernel<kG, kMaxKv, kBlockThreads, UbitsT>;
  static constexpr size_t kSmemBytes = static_cast<size_t>(kMaxKv);

  static void run(
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView uidx,
      const tvm::ffi::TensorView ubits,
      const tvm::ffi::TensorView ulen,
      int64_t num_kv_tokens) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto T = SymbolicSize{"T"};
    auto K = SymbolicSize{"K"};
    auto NG = SymbolicSize{"NG"};
    auto GK = SymbolicSize{"GK"};

    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({NG, GK}).with_dtype<int32_t>().with_device(device).verify(uidx);
    TensorMatcher({NG, GK}).with_dtype<UbitsT>().with_device(device).verify(ubits);
    TensorMatcher({NG}).with_dtype<int32_t>().with_device(device).verify(ulen);

    const int64_t t = T.unwrap();
    const int64_t k = K.unwrap();
    const int64_t ng = NG.unwrap();
    const int64_t gk = GK.unwrap();
    CHECK_HOST(k >= 1) << "K must be >= 1, got " << k;
    CHECK_HOST(gk == static_cast<int64_t>(kG) * k) << "uidx/ubits width must equal G * K";
    CHECK_HOST(ng == (t + static_cast<int64_t>(kG) - 1) / static_cast<int64_t>(kG))
        << "NG must equal ceil(T / G), got " << ng << " for T=" << t << ", G=" << kG;
    CHECK_HOST(num_kv_tokens >= 0 && num_kv_tokens <= static_cast<int64_t>(kMaxKv))
        << "num_kv_tokens (" << num_kv_tokens << ") out of range [0, " << kMaxKv << "]";

    if (ng == 0) {
      return;
    }

    if constexpr (kSmemBytes > 48 * 1024) {
      runtime::set_max_dynamic_smem_per_device<dsa_union_dedup_bitmask_kernel<kG, kMaxKv, kBlockThreads, UbitsT>>(
          device.unwrap(), kSmemBytes);
    }

    LaunchKernel(static_cast<uint32_t>(ng), kBlockThreads, device.unwrap(), kSmemBytes)(
        kernel,
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<int32_t*>(uidx.data_ptr()),
        static_cast<UbitsT*>(ubits.data_ptr()),
        static_cast<int32_t*>(ulen.data_ptr()),
        t,
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(num_kv_tokens));
  }
};

}  // namespace sglang
