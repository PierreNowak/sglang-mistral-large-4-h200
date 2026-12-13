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

// Single-launch SM90 BF16 Batched GEMM for MLA absorbed Q/V projections:
//   Out[m, h, n] = bf16(sum_{k=0}^{K-1} fp32(A[m, h, k]) * fp32(B[h, k, n]))
//
// Designed to replace cuBLASLt's 2-kernel split-K path (splitK GEMM +
// splitKreduce_kernel) on small-M decode / speculative-verify batches
// (1 <= M <= 128, H = 8 local heads on TP8 H200 / SM90):
//   - Kernel A (w_kc): [M, H, K] @ [H, K, N=512] -> [M, H, 512]
//       K in {64, 128, 192} (any K % 32 == 0).
//       kNWarps = 4, kKSplit = 1 -> BLOCK_N = 32 -> grid = (16, 8, grid_m) = 128 CTAs (1-wave fill on 132 SMs).
//   - Kernel B (w_vc): [M, H, K=512] @ [H, 512, N=128] -> [M, H, 128] (contiguous [M, H*128])
//       kNWarps = 1, kKSplit = 4 -> BLOCK_N = 8  -> grid = (16, 8, grid_m) = 128 CTAs with intra-CTA
//       warp split-K (128 K/warp, SMEM reduction) -> zero global split-K, zero splitKreduce.
//
// Exact zero-transpose layout matching forward_mla.py & deepseek_weight_loader.py:
//   - A:   [M, H, K] bf16, stride = (a_s0, a_s1, 1)  (accepts non-contiguous q_nope slices and contiguous attn_output)
//   - B:   [H, K, N] bf16, stride = (b_s0, 1, b_s2)  (K-contiguous N-major w_kc / w_vc directly, no transpose)
//   - Out: [M, H, N] bf16, stride = (o_s0, o_s1, 1)  (contiguous [M, H, N] or [M, H*N].view(M, H, N))
//
// MMA layout:
//   - Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with A = activations (16 M-rows)
//     and B = weights (8 N-columns), so each lane's output accumulator holds adjacent N pairs
//     (n = n0 + 2*t, n0 + 2*t + 1) -> coalesced 32-bit bf16x2 stores with zero epilogue SMEM transpose.
//   - Applies an identical 32-K vector permutation to both A and B (dot products are K-order invariant),
//     allowing 128-bit coalesced uint4 loads (8 bf16 per lane, 32 bf16 per 4-lane quad) with zero shuffles.
//   - Bank-conflict-free SMEM activation slab: K_stride = (K % 64 == 0) ? (K + 32) : K.
//   - Static weights B are loaded into registers BEFORE PDLWaitPrimary so HBM weight latency overlaps
//     with the preceding kernel under Hopper Programmatic Dependent Launch (PDL).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace device::mla_bmm {

SGL_DEVICE void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

}  // namespace device::mla_bmm

struct HopperMlaBmmParams {
  const bf16_t* __restrict__ a;
  const bf16_t* __restrict__ b;
  bf16_t* __restrict__ out;
  int64_t a_s0;
  int64_t a_s1;
  int64_t b_s0;
  int64_t b_s2;
  int64_t o_s0;
  int64_t o_s1;
  uint32_t M;
  uint32_t H;
  uint32_t N;
};

template <uint32_t kK, uint32_t kNWarps, uint32_t kKSplit, uint32_t kMTiles, bool kHalfM, bool kUsePDL>
__global__ __launch_bounds__(kNWarps* kKSplit * 32, 4) void hopper_mla_bmm_bf16_kernel(
    const __grid_constant__ HopperMlaBmmParams params) {
  using namespace device;

  static_assert(kK >= 32 && kK % (kKSplit * 32) == 0, "kK must be a multiple of kKSplit * 32");
  static_assert(kNWarps >= 1 && kKSplit >= 1 && kNWarps * kKSplit <= 8, "invalid warp grid");
  static_assert(!kHalfM || kMTiles == 1, "kHalfM requires kMTiles == 1");

  constexpr uint32_t kWarps = kNWarps * kKSplit;
  constexpr uint32_t kThreads = kWarps * 32;
  constexpr uint32_t kBlockN = 8 * kNWarps;
  constexpr uint32_t kBlockM = kHalfM ? 8 : (kMTiles * 16);
  constexpr uint32_t kKPerWarp = kK / kKSplit;
  constexpr uint32_t kChunks = kKPerWarp / 32;  // 32 bf16 per chunk = 4 lanes x 8 bf16 (uint4)
  constexpr uint32_t kVecsPerRow = kK / 8;
  constexpr uint32_t kTotalVecs = kBlockM * kVecsPerRow;
  // Pad K_stride to 32 (mod 64) bf16 (= 64 mod 128 bytes) so quarter-warps (rows 2q, 2q+1)
  // span all 32 SMEM banks with zero bank conflicts on 16-byte LDS.128.
  constexpr uint32_t kSmemKStride = (kK % 64 == 0) ? (kK + 32) : kK;

  using RedSlot = std::conditional_t<kHalfM, float2, float4>;
  constexpr size_t kRedBytes = kKSplit > 1 ? sizeof(RedSlot) * kKSplit * kNWarps * kMTiles * 32 : 0;
  static_assert(
      sizeof(bf16_t) * kBlockM * kSmemKStride + kRedBytes <= 48 * 1024,
      "static shared memory exceeds 48 KB");

  __shared__ alignas(16) bf16_t s_x[kBlockM * kSmemKStride];
  __shared__ alignas(16)
      RedSlot s_red[kKSplit > 1 ? kKSplit : 1][kKSplit > 1 ? kNWarps : 1][kKSplit > 1 ? kMTiles : 1]
                   [kKSplit > 1 ? 32 : 1];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = get_lane_id();
  const uint32_t n_warp = warp / kKSplit;
  const uint32_t k_warp = warp % kKSplit;
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3

  const uint32_t nb = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t n_warp_base = nb * kBlockN + n_warp * 8;
  const uint32_t n_row = n_warp_base + g;
  const uint32_t k_warp_begin = k_warp * kKPerWarp;

  // Load this warp's entire [8, kKPerWarp] weight tile into registers before PDLWaitPrimary.
  // B is [H, K, N] with stride (b_s0, 1, b_s2), so B[h, k, n_row] is K-contiguous.
  const bf16_t* w_row_ptr =
      params.b + static_cast<int64_t>(h) * params.b_s0 + static_cast<int64_t>(n_row) * params.b_s2 + k_warp_begin +
      t * 8;
  uint4 w_reg[kChunks];
  if (gridDim.z == 1) {
    // Each weight byte is read by a single CTA across the grid -> evict-first streaming load.
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      w_reg[c] = __ldcs(reinterpret_cast<const uint4*>(w_row_ptr + c * 32));
    }
  } else {
    // Multiple M-blocks share the same weight tile -> keep warm in L2.
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      w_reg[c] = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + c * 32));
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const bf16_t* a_head = assume_global(params.a) + static_cast<int64_t>(h) * params.a_s1;
  bf16_t* out_head = assume_global(params.out) + static_cast<int64_t>(h) * params.o_s1;
  const uint32_t n_col = n_warp_base + 2 * t;
  const uint32_t num_m_blocks = div_ceil(params.M, kBlockM);

  for (uint32_t mb = blockIdx.z; mb < num_m_blocks; mb += gridDim.z) {
    if (mb != blockIdx.z) {
      // Ensure previous iteration finished reading s_x (and s_red when kKSplit > 1).
      __syncthreads();
    }

    const uint32_t m_base = mb * kBlockM;

    // Cooperative 128-bit staging of A[m_base : m_base + kBlockM, h, 0 : kK] into s_x,
    // zero-padding OOB token rows so MMA tiles never touch uninitialized SMEM.
#pragma unroll
    for (uint32_t idx = tid; idx < kTotalVecs; idx += kThreads) {
      const uint32_t rm = idx / kVecsPerRow;
      const uint32_t kv = idx - rm * kVecsPerRow;
      const uint32_t gm = m_base + rm;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < params.M) {
        xv = __ldg(reinterpret_cast<const uint4*>(a_head + static_cast<int64_t>(gm) * params.a_s0 + kv * 8));
      }
      *reinterpret_cast<uint4*>(s_x + rm * kSmemKStride + kv * 8) = xv;
    }
    __syncthreads();

    float acc[kMTiles][4];
#pragma unroll
    for (uint32_t mt = 0; mt < kMTiles; ++mt) {
      acc[mt][0] = 0.0f;
      acc[mt][1] = 0.0f;
      acc[mt][2] = 0.0f;
      acc[mt][3] = 0.0f;
    }

    // MMA inner loop: each 32-element K chunk runs 2 m16n8k16 steps on the same
    // 32-K lane permutation of A and B.
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      const uint32_t k_off = k_warp_begin + c * 32 + t * 8;
      const uint32_t b0[2] = {w_reg[c].x, w_reg[c].y};
      const uint32_t b1[2] = {w_reg[c].z, w_reg[c].w};
#pragma unroll
      for (uint32_t mt = 0; mt < kMTiles; ++mt) {
        const uint4 x_lo = *reinterpret_cast<const uint4*>(s_x + (mt * 16 + g) * kSmemKStride + k_off);
        uint4 x_hi;
        if constexpr (kHalfM) {
          x_hi = make_uint4(0u, 0u, 0u, 0u);
        } else {
          x_hi = *reinterpret_cast<const uint4*>(s_x + (mt * 16 + g + 8) * kSmemKStride + k_off);
        }
        const uint32_t a0[4] = {x_lo.x, x_hi.x, x_lo.y, x_hi.y};
        const uint32_t a1[4] = {x_lo.z, x_hi.z, x_lo.w, x_hi.w};
        mla_bmm::mma_bf16_m16n8k16(acc[mt], a0, b0);
        mla_bmm::mma_bf16_m16n8k16(acc[mt], a1, b1);
      }
    }

    const bool is_last_iter = (mb + gridDim.z >= num_m_blocks);

    if constexpr (kKSplit == 1) {
      if (is_last_iter) {
        PDLTriggerSecondary<kUsePDL>();
      }
#pragma unroll
      for (uint32_t mt = 0; mt < kMTiles; ++mt) {
        const uint32_t m_lo = m_base + mt * 16 + g;
        if (m_lo < params.M) {
          *reinterpret_cast<bf16x2_t*>(out_head + static_cast<int64_t>(m_lo) * params.o_s0 + n_col) =
              __float22bfloat162_rn(make_float2(acc[mt][0], acc[mt][1]));
        }
        if constexpr (!kHalfM) {
          const uint32_t m_hi = m_lo + 8;
          if (m_hi < params.M) {
            *reinterpret_cast<bf16x2_t*>(out_head + static_cast<int64_t>(m_hi) * params.o_s0 + n_col) =
                __float22bfloat162_rn(make_float2(acc[mt][2], acc[mt][3]));
          }
        }
      }
    } else {
#pragma unroll
      for (uint32_t mt = 0; mt < kMTiles; ++mt) {
        if constexpr (kHalfM) {
          s_red[k_warp][n_warp][mt][lane] = make_float2(acc[mt][0], acc[mt][1]);
        } else {
          s_red[k_warp][n_warp][mt][lane] = make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
        }
      }
      __syncthreads();
      if (is_last_iter) {
        PDLTriggerSecondary<kUsePDL>();
      }

      auto reduce_and_store = [&](const uint32_t mt) {
        if constexpr (kHalfM) {
          float2 sum = s_red[0][n_warp][mt][lane];
#pragma unroll
          for (uint32_t ks = 1; ks < kKSplit; ++ks) {
            const float2 v = s_red[ks][n_warp][mt][lane];
            sum.x += v.x;
            sum.y += v.y;
          }
          const uint32_t m_lo = m_base + mt * 16 + g;
          if (m_lo < params.M) {
            *reinterpret_cast<bf16x2_t*>(out_head + static_cast<int64_t>(m_lo) * params.o_s0 + n_col) =
                __float22bfloat162_rn(sum);
          }
        } else {
          float4 sum = s_red[0][n_warp][mt][lane];
#pragma unroll
          for (uint32_t ks = 1; ks < kKSplit; ++ks) {
            const float4 v = s_red[ks][n_warp][mt][lane];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
          }
          const uint32_t m_lo = m_base + mt * 16 + g;
          if (m_lo < params.M) {
            *reinterpret_cast<bf16x2_t*>(out_head + static_cast<int64_t>(m_lo) * params.o_s0 + n_col) =
                __float22bfloat162_rn(make_float2(sum.x, sum.y));
          }
          const uint32_t m_hi = m_lo + 8;
          if (m_hi < params.M) {
            *reinterpret_cast<bf16x2_t*>(out_head + static_cast<int64_t>(m_hi) * params.o_s0 + n_col) =
                __float22bfloat162_rn(make_float2(sum.z, sum.w));
          }
        }
      };

      if constexpr (kMTiles <= kKSplit) {
        if (k_warp < kMTiles) {
          reduce_and_store(k_warp);
        }
      } else {
        for (uint32_t mt = k_warp; mt < kMTiles; mt += kKSplit) {
          reduce_and_store(mt);
        }
      }
    }
  }
}

template <uint32_t kK, uint32_t kNWarps, uint32_t kKSplit, bool kUsePDL>
struct HopperMlaBmmBf16Kernel {
  static_assert(kK >= 32 && kK % (kKSplit * 32) == 0, "kK must be a multiple of kKSplit * 32");
  static_assert(kNWarps >= 1 && kKSplit >= 1 && kNWarps * kKSplit <= 8, "invalid warp grid");

  static constexpr uint32_t kBlockN = 8 * kNWarps;
  static constexpr uint32_t kThreads = kNWarps * kKSplit * 32;
  // Cap M-parallel CTA expansion at 512 CTAs (~4 CTAs/SM on 132-SM H200) so small
  // weights stay L2-resident and large-H calls reuse register weights across M tiles.
  static constexpr uint32_t kMaxGridCTAs = 512;

  static void run(const tvm::ffi::TensorView a, const tvm::ffi::TensorView b, const tvm::ffi::TensorView out) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto M_sym = SymbolicSize{"M"};
    auto H_sym = SymbolicSize{"H"};
    auto N_sym = SymbolicSize{"N"};

    TensorMatcher({M_sym, H_sym, kK})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(a);
    TensorMatcher({H_sym, kK, N_sym})
        .with_strides({-1, 1, -1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(b);
    TensorMatcher({M_sym, H_sym, N_sym})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);

    const auto m = static_cast<uint32_t>(M_sym.unwrap());
    const auto h = static_cast<uint32_t>(H_sym.unwrap());
    const auto n = static_cast<uint32_t>(N_sym.unwrap());
    if (m == 0 || h == 0 || n == 0) {
      return;
    }

    CHECK_HOST(n % kBlockN == 0) << "N (" << n << ") must be a multiple of BLOCK_N (" << kBlockN << ")";

    const int64_t a_s0 = a.stride(0);
    const int64_t a_s1 = a.stride(1);
    const int64_t b_s0 = b.stride(0);
    const int64_t b_s2 = b.stride(2);
    const int64_t o_s0 = out.stride(0);
    const int64_t o_s1 = out.stride(1);

    CHECK_HOST(std::bit_cast<uintptr_t>(a.data_ptr()) % 16 == 0) << "A data pointer must be 16-byte aligned";
    CHECK_HOST(m == 1 || a_s0 % 8 == 0) << "A stride(0) must be a multiple of 8 bf16 elements, got " << a_s0;
    CHECK_HOST(h == 1 || a_s1 % 8 == 0) << "A stride(1) must be a multiple of 8 bf16 elements, got " << a_s1;

    CHECK_HOST(std::bit_cast<uintptr_t>(b.data_ptr()) % 16 == 0) << "B data pointer must be 16-byte aligned";
    CHECK_HOST(h == 1 || b_s0 % 8 == 0) << "B stride(0) must be a multiple of 8 bf16 elements, got " << b_s0;
    CHECK_HOST(n == 1 || b_s2 % 8 == 0) << "B stride(2) must be a multiple of 8 bf16 elements, got " << b_s2;

    CHECK_HOST(std::bit_cast<uintptr_t>(out.data_ptr()) % 4 == 0) << "Out data pointer must be 4-byte aligned";
    CHECK_HOST(m == 1 || o_s0 % 2 == 0) << "Out stride(0) must be a multiple of 2 bf16 elements, got " << o_s0;
    CHECK_HOST(h == 1 || o_s1 % 2 == 0) << "Out stride(1) must be a multiple of 2 bf16 elements, got " << o_s1;

    const HopperMlaBmmParams params{
        .a = static_cast<const bf16_t*>(a.data_ptr()),
        .b = static_cast<const bf16_t*>(b.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .a_s0 = a_s0,
        .a_s1 = a_s1,
        .b_s0 = b_s0,
        .b_s2 = b_s2,
        .o_s0 = o_s0,
        .o_s1 = o_s1,
        .M = m,
        .H = h,
        .N = n,
    };

    const uint32_t num_n_blocks = n / kBlockN;
    const DLDevice dev = device.unwrap();

    if (m <= 8) {
      LaunchKernel(dim3(num_n_blocks, h, 1), dim3(kThreads), dev)
          .enable_pdl(kUsePDL)(
              hopper_mla_bmm_bf16_kernel<kK, kNWarps, kKSplit, 1, /*kHalfM=*/true, kUsePDL>, params);
    } else if (m <= 16) {
      LaunchKernel(dim3(num_n_blocks, h, 1), dim3(kThreads), dev)
          .enable_pdl(kUsePDL)(
              hopper_mla_bmm_bf16_kernel<kK, kNWarps, kKSplit, 1, /*kHalfM=*/false, kUsePDL>, params);
    } else {
      const uint32_t num_m_blocks = div_ceil(m, 32u);
      const uint32_t base_ctas = num_n_blocks * h;
      const uint32_t max_grid_m = std::max(1u, kMaxGridCTAs / base_ctas);
      const uint32_t grid_m = std::min(num_m_blocks, max_grid_m);
      LaunchKernel(dim3(num_n_blocks, h, grid_m), dim3(kThreads), dev)
          .enable_pdl(kUsePDL)(
              hopper_mla_bmm_bf16_kernel<kK, kNWarps, kKSplit, 2, /*kHalfM=*/false, kUsePDL>, params);
    }
  }
};

}  // namespace sglang
