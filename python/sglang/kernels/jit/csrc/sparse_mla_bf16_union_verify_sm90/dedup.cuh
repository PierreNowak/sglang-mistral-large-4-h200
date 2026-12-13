/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Kernel 1: Uniform Fibonacci SMEM Open-Addressed Hash Union-Dedup for G=4 Verify.
//
// Deduplicates physical KV pool slot IDs across the 4 speculative draft tokens
// of each request (indices: [BS * 4, K] int32, with -1 sentinels) into:
//   - uidx:  [BS, 4 * K] int32   (unique physical KV slot IDs)
//   - ubits: [BS, 4 * K] uint8   (4-bit ownership mask: bit t iff draft token t selected this slot)
//   - ulen:  [BS]        int32   (number of unique valid slots per request)
//
// Uniform Per-Key Fibonacci Hashing:
//   Maps each physical KV slot ID uniformly across 16,384 SMEM hash slots via
//   ((key ^ (key >> 16)) * 2654435761u) >> 18 (golden-ratio multiplicative hash).
//   Eliminates multi-page cluster chains when sequential or strided pages collide,
//   keeping probe lengths near O(1) at <= 50% load factor (K=2048 -> <= 8,192 keys).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace sparse_mla_bf16_union_verify {

inline constexpr uint32_t kVerifyG = 4u;
inline constexpr uint32_t kDedupHashCap = 16384u;
inline constexpr uint32_t kDedupBlockThreads = 512u;
inline constexpr size_t kDedupSmemBytes =
    static_cast<size_t>(kDedupHashCap) * sizeof(uint32_t) +
    static_cast<size_t>(kDedupHashCap / 4u) * sizeof(uint32_t);  // 64 KiB + 16 KiB = 80 KiB

__global__ void __launch_bounds__(kDedupBlockThreads) dsa_union_dedup_verify_g4_kernel(
    const int32_t* __restrict__ indices,
    int32_t* __restrict__ uidx,
    uint8_t* __restrict__ ubits,
    int32_t* __restrict__ ulen,
    const uint32_t K) {
  constexpr uint32_t kEmpty = 0xffffffffu;
  constexpr uint32_t kHashMask = kDedupHashCap - 1u;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* keys = reinterpret_cast<uint32_t*>(smem_raw);  // [16384] = 64 KiB
  uint32_t* packed_masks = keys + kDedupHashCap;           // [4096]  = 16 KiB
  __shared__ uint32_t s_out_count;

  const uint32_t tid = threadIdx.x;

  // Phase 0: 16B vectorized SMEM init (80 KiB / 512 threads = 160 B/thread).
  const uint4 empty4 = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
#pragma unroll
  for (uint32_t i = tid; i < kDedupHashCap / 4u; i += kDedupBlockThreads) {
    reinterpret_cast<uint4*>(keys)[i] = empty4;
  }
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (uint32_t i = tid; i < kDedupHashCap / 16u; i += kDedupBlockThreads) {
    reinterpret_cast<uint4*>(packed_masks)[i] = zero4;
  }
  if (tid == 0u) {
    s_out_count = 0u;
  }
  __syncthreads();

  // Phase 1: uniform per-key Fibonacci hash insert + per-token ownership bitmask OR.
  // keys[slot] is write-once (kEmpty -> key) during Phase 1, so a plain
  // volatile SMEM load resolves already-present duplicate keys without
  // issuing atomicCAS.
  volatile uint32_t* vkeys = keys;
  auto insert_key = [&](const int32_t val, const uint32_t tok_bit) {
    if (val < 0) return;
    const uint32_t key = static_cast<uint32_t>(val);
    uint32_t slot = ((key ^ (key >> 16)) * 2654435761u) >> 18;  // kDedupHashCap = 16384 = 2^14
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

  const uint32_t req = blockIdx.x;
  const int64_t tok_base = static_cast<int64_t>(req) * static_cast<int64_t>(kVerifyG);

#pragma unroll 1
  for (uint32_t tok = 0u; tok < kVerifyG; ++tok) {
    const int32_t* row_ptr = indices + (tok_base + tok) * static_cast<int64_t>(K);
    const uint32_t tok_bit = 1u << tok;
    if (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
      const uint32_t k4 = K >> 2;
      for (uint32_t idx = tid; idx < k4; idx += kDedupBlockThreads) {
        const int4 v = __ldg(reinterpret_cast<const int4*>(row_ptr) + idx);
        insert_key(v.x, tok_bit);
        insert_key(v.y, tok_bit);
        insert_key(v.z, tok_bit);
        insert_key(v.w, tok_bit);
      }
    } else {
      for (uint32_t idx = tid; idx < K; idx += kDedupBlockThreads) {
        insert_key(__ldg(row_ptr + idx), tok_bit);
      }
    }
  }
  __syncthreads();

  // Phase 2: warp-ballot compaction from SMEM hash table into uidx/ubits.
  const int64_t out_row_offset = static_cast<int64_t>(req) * (static_cast<int64_t>(kVerifyG) * K);
  int32_t* uidx_row = uidx + out_row_offset;
  uint8_t* ubits_row = ubits + out_row_offset;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  for (uint32_t slot = tid; slot < kDedupHashCap; slot += kDedupBlockThreads) {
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
        const uint32_t bits = (word >> ((slot & 3u) << 3)) & 0x0fu;
        uidx_row[out_pos] = static_cast<int32_t>(key);
        ubits_row[out_pos] = static_cast<uint8_t>(bits);
      }
    }
  }
  __syncthreads();

  if (tid == 0u) {
    ulen[req] = static_cast<int32_t>(s_out_count);
  }
}

inline void run_dedup_verify_g4(
    const tvm::ffi::TensorView indices,
    const tvm::ffi::TensorView uidx,
    const tvm::ffi::TensorView ubits,
    const tvm::ffi::TensorView ulen) {
  using namespace host;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto T = SymbolicSize{"T"};
  auto K = SymbolicSize{"K"};
  auto BS = SymbolicSize{"BS"};
  auto GK = SymbolicSize{"GK"};

  TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({BS, GK}).with_dtype<int32_t>().with_device(device).verify(uidx);
  TensorMatcher({BS, GK}).with_dtype<uint8_t>().with_device(device).verify(ubits);
  TensorMatcher({BS}).with_dtype<int32_t>().with_device(device).verify(ulen);

  const int64_t t = T.unwrap();
  const int64_t k = K.unwrap();
  const int64_t bs = BS.unwrap();
  const int64_t gk = GK.unwrap();
  CHECK_HOST(k >= 1) << "K must be >= 1, got " << k;
  CHECK_HOST(t == bs * static_cast<int64_t>(kVerifyG))
      << "indices rows T (" << t << ") must equal 4 * BS (" << bs * 4 << ")";
  CHECK_HOST(gk == static_cast<int64_t>(kVerifyG) * k)
      << "uidx/ubits width (" << gk << ") must equal 4 * K (" << 4 * k << ")";
  CHECK_HOST(gk * 2 <= static_cast<int64_t>(kDedupHashCap))
      << "4 * K (" << gk << ") exceeds half of kDedupHashCap (" << kDedupHashCap << ")";

  if (bs == 0) {
    return;
  }

  runtime::set_max_dynamic_smem_per_device<dsa_union_dedup_verify_g4_kernel>(device.unwrap(), kDedupSmemBytes);

  LaunchKernel(static_cast<uint32_t>(bs), kDedupBlockThreads, device.unwrap(), kDedupSmemBytes)(
      dsa_union_dedup_verify_g4_kernel,
      static_cast<const int32_t*>(indices.data_ptr()),
      static_cast<int32_t*>(uidx.data_ptr()),
      static_cast<uint8_t*>(ubits.data_ptr()),
      static_cast<int32_t*>(ulen.data_ptr()),
      static_cast<uint32_t>(k));
}

}  // namespace sparse_mla_bf16_union_verify
}  // namespace sglang
