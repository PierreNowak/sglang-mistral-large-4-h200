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

// Phase 5B V2: SM90 BF16-KV G=4 Per-Request Union-Packed Sparse MLA Verify Attention Kernel.
//
// Architecture:
//   - Grid = (BS, S, 1) where BS = requests, S = static split-K factor (target ~128 CTAs on 132 SMs).
//   - Block = 384 threads (3 warpgroups):
//       WG0 (tid 0..127,   reg_alloc<232>): Consumer 0, D_V in [0, 256), cooperative Split-D over all B_K=64 blocks
//       WG1 (tid 128..255, reg_alloc<232>): Consumer 1, D_V in [256, 512), cooperative Split-D over all B_K=64 blocks
//       WG2 (tid 256..383, reg_dealloc<40>): Pure streaming paged cp.async DMA producer (16 toks/warp, L2::128B)
//   - ZERO Cross-WG Barriers in Mainloop & Epilogue reduce_L:
//       Both WG0 and WG1 compute QK + online softmax on the exact same B_K=64 KV blocks,
//       eliminating sS/sM/sL exchange buffers and all in-loop NamedBarriers.
//   - ZERO V-transpose & ZERO sVt SMEM:
//       SM90_64x256x16_F32BF16BF16_RS<GMMA::Major::K, GMMA::Major::MN> consumes
//       k[slot].nope directly via tile_to_shape(Layout_MN_SW128_Atom<bf16>, Shape<_256, _64>, Step<_2, _1>),
//       which is bit-identical to KSlotBF16's 4x (64, 64) K_SW128 layout.
//   - 2-stage k[0..1] double buffer (222,208 B <= 232,448 B at D_QK=576; 197,632 B at D_QK=512).
//   - Fused BF16 Q prologue (accepts split q_nope/q_rope or concatenated q_nope, plus NoPE D_QK=512).
//   - Kernel 3: L2-resident warp-parallel FP32 split-K combine writing vectorized BF16 [BS * 4, 8, 512].

#pragma once

#include <dlpack/dlpack.h>

#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/bfloat16.h>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>

#include "params.h"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

namespace sm90 {
namespace bf16_verify {

using namespace cute;
using bf16 = cutlass::bfloat16_t;
using transac_bar_t = cutlass::arch::ClusterTransactionBarrier;
using cutlass::arch::fence_barrier_init;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::NamedBarrier;

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ void cp_async_cg_l2_128B(const void* src, void* dst, bool pred) {
  const uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
      :: "r"(dst_addr), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ int get_AorC_row_idx(int local_row_idx, int idx_in_warpgroup) {
  return (idx_in_warpgroup / 32) * 16 + local_row_idx * 8 + ((idx_in_warpgroup % 32) / 4);
}

// Convert SM90 WGMMA accumulator layout ((2, 2, N/8), MMA_M, MMA_N) to BF16 A-reg layout
// ((2, 2, 2), MMA_M, (N/16, MMA_N)). Exact BF16 path from FlashAttention-3 / FlashMLA.
template <typename MMA_Traits, typename Layout0>
__device__ __forceinline__ auto convert_layout_acc_Aregs_bf16(Layout0 acc_layout) {
  static_assert(decltype(rank<0>(acc_layout))::value == 3);
  static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
  static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
  static_assert(decltype(rank(acc_layout))::value == 3);
  static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
  static_assert(sizeof(typename MMA_Traits::ValTypeA) == 2);
  auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N / 16))
  return make_layout(
      make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)),
      get<1>(acc_layout),
      coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}

template <typename Engine, typename Layout, typename EngineOut>
__device__ __forceinline__ void convert_f32_to_bf16_frag(
    Tensor<Engine, Layout> const& tensor, Tensor<EngineOut, Layout>& out) {
  using From_type = typename Engine::value_type;
  using To_type = typename EngineOut::value_type;
  static_assert(sizeof(From_type) == 4 && sizeof(To_type) == 2);
  static_assert(CUTE_STATIC_V(size(tensor)) % 2 == 0);
  Tensor frag = recast<cutlass::Array<From_type, 2> const>(tensor);
  Tensor out_frg = recast<cutlass::Array<To_type, 2>>(out);
  static_assert(size(frag) == size(out_frg));
  cutlass::NumericArrayConverter<To_type, From_type, 2> convert_op;
#pragma unroll
  for (int i = 0; i < size(frag); ++i) {
    out_frg[i] = convert_op(frag[i]);
  }
}

template <bool DoArrive = true, typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__device__ __forceinline__ void gemm_ss(
    bool clear_accum,
    TiledMma tiled_mma,
    Tensor0 const& sA,
    Tensor1 const& sB,
    Tensor2& rC_frag,
    int idx_in_warpgroup) {
  ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
  Tensor sA_frag = thr_mma.partition_fragment_A(sA);
  Tensor sB_frag = thr_mma.partition_fragment_B(sB);
  static_assert(size<2>(sA_frag) == size<2>(sB_frag));

  if constexpr (DoArrive) {
    warpgroup_fence_operand(rC_frag);
    warpgroup_arrive();
  }
  tiled_mma.accumulate_ = clear_accum ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < size<2>(sA_frag); ++k) {
    cute::gemm(tiled_mma, sA_frag(_, _, k), sB_frag(_, _, k), rC_frag);
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  if constexpr (DoArrive) {
    warpgroup_fence_operand(rC_frag);
  }
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__device__ __forceinline__ void gemm_rs(
    bool clear_accum,
    TiledMma tiled_mma,
    Tensor0& rA_frag,
    Tensor1 const& sB,
    Tensor2& rC_frag,
    int idx_in_warpgroup) {
  ThrMMA thr_mma = tiled_mma.get_slice(idx_in_warpgroup);
  Tensor sB_frag = thr_mma.partition_fragment_B(sB);
  constexpr int kNumK = decltype(size<2>(rA_frag))::value;
  static_assert(kNumK == decltype(size<2>(sB_frag))::value);

  warpgroup_fence_operand(rA_frag);
  warpgroup_fence_operand(rC_frag);
  warpgroup_arrive();
  tiled_mma.accumulate_ = clear_accum ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < kNumK; ++k) {
    cute::gemm(tiled_mma, rA_frag(_, _, k), sB_frag(_, _, k), rC_frag);
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_fence_operand(rC_frag);
  warpgroup_fence_operand(rA_frag);
}

// ============================================================================
// Modular SMEM Storage Traits (1024B-aligned for SW128; ready for future KV formats)
// ============================================================================

template <int D>
struct QStorageBF16;

template <>
struct alignas(1024) QStorageBF16<576> {
  alignas(1024) array_aligned<bf16, 8 * 64 * 64> nope;  // 65,536 B (8 tiles of 64x64 SW128)
  alignas(1024) array_aligned<bf16, 1 * 64 * 64> rope;  //  8,192 B (1 tile  of 64x64 SW128)
};  // 73,728 B (exact multiple of 1024 B)

template <>
struct alignas(1024) QStorageBF16<512> {
  alignas(1024) array_aligned<bf16, 8 * 64 * 64> nope;  // 65,536 B
};  // 65,536 B (exact multiple of 1024 B)

template <int D>
struct KSlotBF16;

template <>
struct alignas(1024) KSlotBF16<576> {
  alignas(1024) array_aligned<bf16, 8 * 64 * 64> nope;  // 65,536 B (8 tiles of 64x64 SW128; reused directly as sV!)
  alignas(1024) array_aligned<bf16, 1 * 64 * 64> rope;  //  8,192 B (1 tile  of 64x64 SW128)
};  // 73,728 B (exact multiple of 1024 B)

template <>
struct alignas(1024) KSlotBF16<512> {
  alignas(1024) array_aligned<bf16, 8 * 64 * 64> nope;  // 65,536 B
};  // 65,536 B (exact multiple of 1024 B)

template <typename Kernel>
__global__ void sparse_mla_bf16_union_verify_sm90_kernel(
    __grid_constant__ const SparseMlaBf16UnionVerifyParams params);

// ============================================================================
// Kernel 2: SM90 Warp-Specialized Paged Split-K BF16 Attention
// ============================================================================

template <int D_QK>
struct SparseMlaBf16UnionVerifyKernel {
  static_assert(D_QK == 512 || D_QK == 576, "Only D_QK == 512 (NoPE) or D_QK == 576 (RoPE) supported");

  static constexpr int B_H = 64;          // 32 real rows (4 draft toks x 8 heads) + 32 zero-pad
  static constexpr int REAL_ROWS = 32;    // 4 * 8
  static constexpr int B_K = 64;          // 64 unique KV tokens per block
  static constexpr int D_V = 512;         // 256 per consumer warpgroup
  static constexpr int NUM_STAGES = 2;    // 2-stage k[0..1] double buffer (128 KV toks in-flight)
  static constexpr int NUM_THREADS = 384; // WG0 (128) + WG1 (128) + WG2 (128)
  static constexpr int O_BUF_STRIDE = 520;  // 512 + 8 float pad -> 0 bank conflicts on float2 STS & float4 LDS

  // 3 distinct user NamedBarriers (zero in-loop cross-WG barriers).
  enum NamedBarriers : uint32_t {
    q_load_done = 0,       // Pre-loop  (256 = WG0 + WG1): Q load + pad complete
    epilogue_enter = 1,    // Post-loop (256 = WG0 + WG1): mainloop & WG2 complete before epilogue union
    epilogue_flush = 2,    // Post-loop (256 = WG0 + WG1): o_buf staged, ready for coalesced float4 flush
  };

  // ========================================================================
  // SMEM Layouts (SW128 BF16)
  // ========================================================================
  using SmemLayoutQ_Tile = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<B_H>, _64>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));
  using SmemLayoutK_Tile = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<B_K>, _64>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // ZERO V-transpose view of k[slot].nope + WG_ID * (4 * 64 * 64):
  //   Layout_MN_SW128_Atom<bf16> is (64, 8):(1, 64) o Swizzle<3,3,3>.
  //   With Step<_2, _1>, K-tiles (stride 512) are inner and N-tiles (stride 8*512 = 4096 = 64*64) are outer:
  //     offset(n = 64*t + c, k) = t * (64 * 64) + k * 64 + (c ^ ((k & 7) << 3))
  //   which is bit-for-bit identical to KSlotBF16's 4 consecutive (64, 64) K_SW128 tiles!
  using SmemLayoutV_Half = decltype(coalesce(
      tile_to_shape(GMMA::Layout_MN_SW128_Atom<bf16>{}, Shape<Int<D_V / 2>, Int<B_K>>{}, Step<_2, _1>{}),
      Shape<_1, _1>{}));

  // ========================================================================
  // SM90 Native BF16 WGMMA Atoms (FP32 Accumulate)
  // ========================================================================
  using TiledMMA_QK = decltype(make_tiled_mma(
      GMMA::ss_op_selector<bf16, bf16, float, Shape<Int<B_H>, Int<B_K>, _16>, GMMA::Major::K, GMMA::Major::K>(),
      Layout<Shape<_1, _1, _1>>{}));
  using TiledMMA_PV = decltype(make_tiled_mma(
      GMMA::rs_op_selector<bf16, bf16, float, Shape<Int<B_H>, Int<D_V / 2>, _16>, GMMA::Major::K, GMMA::Major::MN>(),
      Layout<Shape<_1, _1, _1>>{}));

  // ========================================================================
  // Shared Memory Plan (<= 232,448 B SM90 opt-in limit)
  //   D_QK=576: 73,728 (q) + 147,456 (work.mainloop) + 176 (meta) -> 222,208 B (10,240 B spare)
  //   D_QK=512: 65,536 (q) + 131,072 (work.mainloop) + 176 (meta) -> 197,632 B (34,816 B spare)
  // ========================================================================
  struct SharedStorage {
    QStorageBF16<D_QK> q;

    union {
      struct {
        KSlotBF16<D_QK> k[NUM_STAGES];                 // 147,456 B (D=576) / 131,072 B (D=512)
      } mainloop;

      struct {
        alignas(128) float o_buf[REAL_ROWS][O_BUF_STRIDE];  // 66,560 B (FP32 partial output staging)
      } epilogue;
    } work;

    // Always-live metadata (176 B):
    alignas(16) uint8_t kv_mask[NUM_STAGES][B_K];           // 128 B
    alignas(8) transac_bar_t bar_k_ready_nope[NUM_STAGES];  //  16 B (128 cp.async + 64 kv_mask generic)
    alignas(8) transac_bar_t bar_k_ready_rope[NUM_STAGES];  //  16 B (128 cp.async, D_QK == 576)
    alignas(8) transac_bar_t bar_k_free[NUM_STAGES];        //  16 B (256 = 128 WG0 + 128 WG1)
  };

  static_assert(sizeof(QStorageBF16<D_QK>) % 1024 == 0, "QStorageBF16 must be 1024B-aligned for SW128");
  static_assert(sizeof(KSlotBF16<D_QK>) % 1024 == 0, "KSlotBF16 must be 1024B-aligned for SW128");
  static_assert(offsetof(SharedStorage, q) % 1024 == 0, "q must be 1024B-aligned");
  static_assert(offsetof(SharedStorage, work) % 1024 == 0, "work.mainloop.k must be 1024B-aligned");
  static_assert(
      sizeof(SharedStorage) <= 232448,
      "SharedStorage exceeds SM90 227 KiB (232,448 B) opt-in shared memory limit");

  // ========================================================================
  // Symmetric Consumer Warpgroup Implementation (WG_ID in {0, 1})
  // ========================================================================
  template <int WG_ID>
  static __device__ __forceinline__ void run_consumer(
      const SparseMlaBf16UnionVerifyParams& params,
      SharedStorage& plan,
      int req,
      int split,
      int idx_in_warpgroup,
      int split_blocks) {
    // --------------------------------------------------------
    // Cooperative BF16 Q Prologue:
    //   WG0 loads real rows 0..31 (4 draft toks x 8 heads) directly via cp.async
    //   WG1 zeroes padded rows 32..63
    // --------------------------------------------------------
    if constexpr (WG_ID == 0) {
      const int w = idx_in_warpgroup >> 5;     // 0..3 -> draft token index within request
      const int lane = idx_in_warpgroup & 31;  // 0..31
      const int global_t = req * 4 + w;
      const int row_base = w * 8;
      const bf16* q_nope_tok = params.q_nope + static_cast<int64_t>(global_t) * params.stride_q_nope_t;

      // NoPE: 512 bf16 = 64 x 16B chunks = 2 passes x 32 lanes (4 tiles per pass)
      const int tile_in_4 = lane >> 3;       // 0..3
      const int col_64 = (lane & 7) * 8;     // 0, 8, ..., 56 bf16
      const int g_col_p0 = lane * 8;         // 0..248
      const int g_col_p1 = 256 + lane * 8;   // 256..504
      bf16* sQ_p0 = plan.q.nope.data() + tile_in_4 * (B_H * 64) + row_base * 64;
      bf16* sQ_p1 = plan.q.nope.data() + (4 + tile_in_4) * (B_H * 64) + row_base * 64;

      CUTE_UNROLL
      for (int h = 0; h < 8; ++h) {
        const bf16* q_head = q_nope_tok + static_cast<int64_t>(h) * params.stride_q_nope_h;
        const int sw_col = col_64 ^ ((h & 7) << 3);
        cp_async_cg_l2_128B(q_head + g_col_p0, sQ_p0 + h * 64 + sw_col, true);
        cp_async_cg_l2_128B(q_head + g_col_p1, sQ_p1 + h * 64 + sw_col, true);
      }

      if constexpr (D_QK == 576) {
        // RoPE: 64 bf16 = 8 x 16B chunks -> 4 heads per pass x 2 passes = 8 heads
        const int h_in_4 = lane >> 3;        // 0..3
        const int rope_col = (lane & 7) * 8; // 0, 8, ..., 56
        const bf16* q_rope_tok = (params.q_rope != nullptr)
                                     ? (params.q_rope + static_cast<int64_t>(global_t) * params.stride_q_rope_t)
                                     : nullptr;
        CUTE_UNROLL
        for (int p = 0; p < 2; ++p) {
          const int h = p * 4 + h_in_4;
          const bf16* src_rope =
              (q_rope_tok != nullptr)
                  ? (q_rope_tok + static_cast<int64_t>(h) * params.stride_q_rope_h + rope_col)
                  : (q_nope_tok + static_cast<int64_t>(h) * params.stride_q_nope_h + 512 + rope_col);
          const int sw_col = rope_col ^ ((h & 7) << 3);
          cp_async_cg_l2_128B(src_rope, plan.q.rope.data() + (row_base + h) * 64 + sw_col, true);
        }
      }
      asm volatile("cp.async.commit_group;\n" ::);
      asm volatile("cp.async.wait_group 0;\n" ::);
    } else {
      // WG1 zeroes padded rows 32..63 in all 8 NoPE tiles (+ 1 RoPE tile for D_QK=576).
      // Each tile's rows 32..63 occupy [32*64, 64*64) bf16 = 4,096 B = 256 x uint4.
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      CUTE_UNROLL
      for (int t = 0; t < 8; ++t) {
        uint4* dst = reinterpret_cast<uint4*>(plan.q.nope.data() + t * (B_H * 64) + 32 * 64);
        dst[idx_in_warpgroup] = zero4;
        dst[128 + idx_in_warpgroup] = zero4;
      }
      if constexpr (D_QK == 576) {
        uint4* dst = reinterpret_cast<uint4*>(plan.q.rope.data() + 32 * 64);
        dst[idx_in_warpgroup] = zero4;
        dst[128 + idx_in_warpgroup] = zero4;
      }
    }
    fence_view_async_shared();
    NamedBarrier::arrive_and_wait(256, NamedBarriers::q_load_done);

    // --------------------------------------------------------
    // Register Fragments & Per-Thread Ownership Masks
    // --------------------------------------------------------
    float rM[2] = {-INFINITY, -INFINITY};
    float rL[2] = {0.0f, 0.0f};
    Tensor rO = partition_fragment_C(TiledMMA_PV{}, Shape<Int<B_H>, Int<D_V / 2>>{});
    Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_K>>{});
    cute::fill(rO, 0.0f);

    using rP_bf16_layout_t = decltype(convert_layout_acc_Aregs_bf16<TiledMMA_PV>(
        partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_K>>{}).layout()));
    Tensor rP_bf16 = make_tensor<bf16>(rP_bf16_layout_t{});

    // Warps 2 & 3 own zero-padded rows 32..63: keep rP_bf16 permanently zero and
    // skip mask_rP / online_softmax_local / rescale_rO / bf16 conversion in the loop.
    if (idx_in_warpgroup >= 64) {
      auto rP_u32 = recast<uint32_t>(rP_bf16);
      CUTE_UNROLL
      for (int i = 0; i < size(rP_u32); ++i) {
        rP_u32(i) = 0u;
      }
    }

    const int my_row0 = get_AorC_row_idx(0, idx_in_warpgroup);
    const int my_row1 = get_AorC_row_idx(1, idx_in_warpgroup);
    const uint8_t tok_bit0 = (my_row0 < REAL_ROWS) ? static_cast<uint8_t>(1u << (my_row0 >> 3)) : 0u;
    const uint8_t tok_bit1 = (my_row1 < REAL_ROWS) ? static_cast<uint8_t>(1u << (my_row1 >> 3)) : 0u;
    const int lane_col = (idx_in_warpgroup & 3) * 2;
    const float sm_scale_div_log2 = params.sm_scale_div_log2;

    // --------------------------------------------------------
    // Core Sub-Operations
    // --------------------------------------------------------
    auto make_sV_half = [&](int slot_idx) __attribute__((always_inline)) {
      return make_tensor(
          make_smem_ptr(plan.work.mainloop.k[slot_idx].nope.data() + WG_ID * (4 * B_K * 64)),
          SmemLayoutV_Half{});
    };

    auto qkt_gemm_nope = [&](int slot_idx) __attribute__((always_inline)) {
      TiledMMA_QK tiled_mma_QK;
      const bf16* q_ptr = plan.q.nope.data();
      const bf16* k_ptr = plan.work.mainloop.k[slot_idx].nope.data();
      warpgroup_fence_operand(rP);
      warpgroup_arrive();
      CUTE_UNROLL
      for (int t = 0; t < 8; ++t) {
        Tensor sQ_tile = make_tensor(make_smem_ptr(q_ptr + t * (B_H * 64)), SmemLayoutQ_Tile{});
        Tensor sK_tile = make_tensor(make_smem_ptr(k_ptr + t * (B_K * 64)), SmemLayoutK_Tile{});
        gemm_ss<false>(t == 0, tiled_mma_QK, sQ_tile, sK_tile, rP, idx_in_warpgroup);
      }
      warpgroup_fence_operand(rP);
      warpgroup_commit_batch();
    };

    auto qkt_gemm_rope = [&](int slot_idx) __attribute__((always_inline)) {
      if constexpr (D_QK == 576) {
        TiledMMA_QK tiled_mma_QK;
        Tensor sQ_rope = make_tensor(make_smem_ptr(plan.q.rope.data()), SmemLayoutQ_Tile{});
        Tensor sK_rope = make_tensor(make_smem_ptr(plan.work.mainloop.k[slot_idx].rope.data()), SmemLayoutK_Tile{});
        gemm_ss<true>(false, tiled_mma_QK, sQ_rope, sK_rope, rP, idx_in_warpgroup);
        warpgroup_commit_batch();
      }
    };

    auto mask_rP = [&](int slot_idx) __attribute__((always_inline)) {
      const uint8_t* mask_row = plan.kv_mask[slot_idx];
      CUTE_UNROLL
      for (int c = 0; c < size(rP) / 4; ++c) {
        const int col = 8 * c + lane_col;
        const uint16_t m2 = *reinterpret_cast<const uint16_t*>(mask_row + col);
        const uint8_t m_lo = static_cast<uint8_t>(m2 & 0xffu);
        const uint8_t m_hi = static_cast<uint8_t>(m2 >> 8);
        if ((m_lo & tok_bit0) == 0u) rP(4 * c) = -INFINITY;
        if ((m_hi & tok_bit0) == 0u) rP(4 * c + 1) = -INFINITY;
        if ((m_lo & tok_bit1) == 0u) rP(4 * c + 2) = -INFINITY;
        if ((m_hi & tok_bit1) == 0u) rP(4 * c + 3) = -INFINITY;
      }
    };

    auto rescale_rO_row = [&](int row, float sf) __attribute__((always_inline)) {
      if (row == 0) {
        CUTE_UNROLL
        for (int i = 0; i < size(rO); i += 4) {
          rO(i) *= sf;
          rO(i + 1) *= sf;
        }
      } else {
        CUTE_UNROLL
        for (int i = 2; i < size(rO); i += 4) {
          rO(i) *= sf;
          rO(i + 1) *= sf;
        }
      }
    };

    // NaN-safe local online softmax (Warps 0 & 1 only): handles all-masked (-INFINITY) rows without NaN.
    auto online_softmax_local = [&]() __attribute__((always_inline)) {
      CUTE_UNROLL
      for (int row_idx = 0; row_idx < 2; ++row_idx) {
        float cur_max = -INFINITY;
        CUTE_UNROLL
        for (int i = row_idx * 2; i < size(rP); i += 4) {
          cur_max = max(cur_max, max(rP(i), rP(i + 1)));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 2));

        if (cur_max == -INFINITY) {
          // Every KV token in this block is masked out for this row.
          CUTE_UNROLL
          for (int i = row_idx * 2; i < size(rP); i += 4) {
            rP(i) = 0.0f;
            rP(i + 1) = 0.0f;
          }
        } else {
          cur_max *= sm_scale_div_log2;
          const float prev_m = rM[row_idx];
          const float new_m = (prev_m == -INFINITY) ? cur_max : max(prev_m, cur_max);
          rM[row_idx] = new_m;
          const float scale_for_o = (prev_m == -INFINITY) ? 0.0f : exp2f(prev_m - new_m);
          if (scale_for_o != 1.0f && prev_m != -INFINITY) {
            rescale_rO_row(row_idx, scale_for_o);
          }
          const float neg_new_m = -new_m;
          float cur_sum = 0.0f;
          CUTE_UNROLL
          for (int i = row_idx * 2; i < size(rP); i += 4) {
            const float p0 = exp2f(fmaf(rP(i), sm_scale_div_log2, neg_new_m));
            const float p1 = exp2f(fmaf(rP(i + 1), sm_scale_div_log2, neg_new_m));
            rP(i) = p0;
            rP(i + 1) = p1;
            cur_sum += p0 + p1;
          }
          rL[row_idx] = (prev_m == -INFINITY) ? cur_sum : fmaf(rL[row_idx], scale_for_o, cur_sum);
        }
      }

      Tensor rP_acc = make_tensor(rP.data(), rP_bf16_layout_t{});
      convert_f32_to_bf16_frag(rP_acc, rP_bf16);
    };

    // --------------------------------------------------------
    // Cooperative Split-D Main Loop (1 B_K=64 block/iter, 2-stage full DMA||Compute overlap)
    //   Releasing k[s] immediately after PV(b) (before waiting on k[s^1]) guarantees
    //   WG2 always has a free slot to stream b+2 in parallel with QK+softmax+PV of b+1,
    //   AND keeps rP and rP_bf16 non-overlapping in liveness (zero register spills!).
    // --------------------------------------------------------
    CUTE_NO_UNROLL
    for (int b = 0; b < split_blocks; ++b) {
      const int s = b & 1;
      const uint32_t ph = static_cast<uint32_t>((b >> 1) & 1);

      // Step 1: Wait for k[s] (WG2 simultaneously streams k[s^1]!) and compute QK(b)
      plan.bar_k_ready_nope[s].wait(ph);
      qkt_gemm_nope(s);
      if constexpr (D_QK == 576) {
        plan.bar_k_ready_rope[s].wait(ph);
        qkt_gemm_rope(s);
      }
      warpgroup_wait<0>();
      warpgroup_fence_operand(rP);

      // Step 2: Mask + Online softmax + FP32->BF16 P conversion (Warps 0 & 1 only)
      if (idx_in_warpgroup < 64) {
        mask_rP(s);
        online_softmax_local();
      }

      // Step 3: PV(b) on k[s].nope -> release k[s] back to WG2 immediately
      {
        Tensor sV = make_sV_half(s);
        gemm_rs(false, TiledMMA_PV{}, rP_bf16, sV, rO, idx_in_warpgroup);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(rO);
        warpgroup_fence_operand(rP_bf16);
      }
      plan.bar_k_free[s].arrive();
    }

    // --------------------------------------------------------
    // Epilogue (unioned over work.mainloop):
    //   1. Barrier ensures both WGs (and thus all WG2 cp.async) finished work.mainloop.
    //   2. Local 4-lane warp XOR reduce_L (both WGs hold identical rM & rL -> zero sL exchange!).
    //   3. Warps 0..1 (real rows 0..31) write normalized FP32 rO to o_buf[32][520]
    //      with 0 bank conflicts; WG1 writes base-2 lse_partial[req, split, 0..31].
    //   4. All 256 threads flush o_buf -> o_partial via coalesced float4 stores.
    // --------------------------------------------------------
    NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_enter);

    const int64_t split_linear = static_cast<int64_t>(req) * params.num_splits + split;

    // Only warps 0 & 1 own real rows 0..31; warps 2 & 3 own zero-padded rows 32..63.
    if (idx_in_warpgroup < 64) {
      rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 1);
      rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 2);
      rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 1);
      rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 2);

      const float inv_l0 = (rL[0] > 0.0f) ? (1.0f / rL[0]) : 0.0f;
      const float inv_l1 = (rL[1] > 0.0f) ? (1.0f / rL[1]) : 0.0f;
      const int col_base = WG_ID * (D_V / 2) + lane_col;

      float* o_row0 = plan.work.epilogue.o_buf[my_row0] + col_base;
      float* o_row1 = plan.work.epilogue.o_buf[my_row1] + col_base;
      CUTE_UNROLL
      for (int j = 0; j < (D_V / 2) / 8; ++j) {
        *reinterpret_cast<float2*>(o_row0 + 8 * j) = make_float2(rO(4 * j + 0) * inv_l0, rO(4 * j + 1) * inv_l0);
        *reinterpret_cast<float2*>(o_row1 + 8 * j) = make_float2(rO(4 * j + 2) * inv_l1, rO(4 * j + 3) * inv_l1);
      }

      if constexpr (WG_ID == 1) {
        if ((idx_in_warpgroup & 3) == 0) {
          float* lse_out = params.lse_partial + split_linear * REAL_ROWS;
          lse_out[my_row0] = (rL[0] > 0.0f) ? (log2f(rL[0]) + rM[0]) : -INFINITY;
          lse_out[my_row1] = (rL[1] > 0.0f) ? (log2f(rL[1]) + rM[1]) : -INFINITY;
        }
      }
    }

    NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_flush);

    // Coalesced float4 flush: 256 threads x 16 iters = 4,096 float4 = 32 x 512 FP32.
    const int tid256 = static_cast<int>(threadIdx.x);
    const int col4 = tid256 & 127;
    const int row_half = tid256 >> 7;
    float4* gO_split = reinterpret_cast<float4*>(params.o_partial + split_linear * (REAL_ROWS * D_V));
    CUTE_UNROLL
    for (int r2 = 0; r2 < REAL_ROWS / 2; ++r2) {
      const int r_row = r2 * 2 + row_half;
      gO_split[r_row * (D_V / 4) + col4] =
          reinterpret_cast<const float4*>(plan.work.epilogue.o_buf[r_row])[col4];
    }
  }

  // ========================================================================
  // Main Device Entry
  // ========================================================================
  static __device__ __forceinline__ void devfunc(const SparseMlaBf16UnionVerifyParams& params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int req = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);

    const int raw_u = __ldg(params.ulen + req);
    const int u = (raw_u < 0) ? 0 : ((raw_u > params.max_u) ? params.max_u : raw_u);
    const int num_blocks = (u + B_K - 1) >> 6;
    const int base = num_blocks / params.num_splits;
    const int rem = num_blocks % params.num_splits;
    const int blk_start = split * base + (split < rem ? split : rem);
    const int split_blocks = base + (split < rem ? 1 : 0);

    // Fast clean exit on empty splits (u == 0 or num_blocks < num_splits):
    // write lse_partial = -INFINITY for all 32 rows and return before touching barriers.
    if (split_blocks == 0) {
      if (threadIdx.x < REAL_ROWS) {
        const int64_t split_linear = static_cast<int64_t>(req) * params.num_splits + split;
        params.lse_partial[split_linear * REAL_ROWS + threadIdx.x] = -INFINITY;
      }
      return;
    }

    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = static_cast<int>(threadIdx.x) & 127;

    extern __shared__ char wksp_buf[];
    SharedStorage& plan = *reinterpret_cast<SharedStorage*>(wksp_buf);

    if (warp_idx == 0 && elect_one_sync()) {
      CUTE_UNROLL
      for (int s = 0; s < NUM_STAGES; ++s) {
        plan.bar_k_ready_nope[s].init(128 + 64);  // 128 cp.async arrives + 64 kv_mask generic arrives
        if constexpr (D_QK == 576) {
          plan.bar_k_ready_rope[s].init(128);     // 128 cp.async arrives
        }
        plan.bar_k_free[s].init(256);             // 128 WG0 + 128 WG1
      }
      fence_barrier_init();
    }
    __syncthreads();

    if (warpgroup_idx == 0) {
      cutlass::arch::warpgroup_reg_alloc<232>();
      run_consumer<0>(params, plan, req, split, idx_in_warpgroup, split_blocks);
    } else if (warpgroup_idx == 1) {
      cutlass::arch::warpgroup_reg_alloc<232>();
      run_consumer<1>(params, plan, req, split, idx_in_warpgroup, split_blocks);
    } else {
      // ================================================================
      // Producer WG2: Pure Streaming Paged DMA (B_K=64, 16 toks/warp, L2::128B)
      //   1-block software-pipelined uidx/ubits prefetch + zero-bank-conflict SW128
      // ================================================================
      cutlass::arch::warpgroup_reg_dealloc<40>();

      const int w = idx_in_warpgroup >> 5;     // 0..3 (each warp loads 16 KV tokens)
      const int lane = idx_in_warpgroup & 31;  // 0..31

      const int64_t req_u_base = static_cast<int64_t>(req) * params.max_u;
      const int32_t* gIndices = params.uidx + req_u_base;
      const uint8_t* gUbits = params.ubits + req_u_base;
      const bf16* gKV = params.kv;
      const int64_t kv_row_stride = params.stride_kv_s_kv;

      // 4 tokens per warp per group x 4 groups = 16 tokens/warp; 8 lanes/tok x 16B = 128B cache line.
      const int tok_in_4 = lane >> 3;          // 0..3
      const int col_64 = (lane & 7) * 8;       // 0, 8, ..., 56 bf16
      const bf16* gKV_col = gKV + col_64;

      auto load_blk_meta = [&](int blk_idx, int32_t& tok_out, uint8_t& mask_out) __attribute__((always_inline)) {
        if (lane < 16) {
          const int offs = (blk_start + blk_idx) * B_K + w * 16 + lane;
          int t = 0;
          uint8_t m = 0u;
          if (offs < u) {
            t = __ldg(gIndices + offs);
            if (t >= 0 && t < params.s_kv) {
              m = __ldg(gUbits + offs) & 0x0fu;
            } else {
              t = 0;
            }
          }
          tok_out = t;
          mask_out = m;
        }
      };

      // Prefetch block 0 metadata before loop (split_blocks > 0 guaranteed).
      int32_t cur_tok = 0;
      uint8_t cur_mask = 0u;
      load_blk_meta(0, cur_tok, cur_mask);

      CUTE_NO_UNROLL
      for (int b = 0; b < split_blocks; ++b) {
        const int s = b & 1;
        const uint32_t ph = static_cast<uint32_t>((b >> 1) & 1);

        // 1. Software-pipeline next block's uidx/ubits __ldg BEFORE bar_k_free wait.
        int32_t next_tok = 0;
        uint8_t next_mask = 0u;
        if (b + 1 < split_blocks) {
          load_blk_meta(b + 1, next_tok, next_mask);
        }

        // 2. First 2 blocks fill ring slots 0..1 immediately; b >= 2 waits for (b - 2) release.
        if (b >= NUM_STAGES) {
          plan.bar_k_free[s].wait(ph ^ 1u);
        }

        // 3. Publish kv_mask[s] and arrive generic proxy (4 warps x 16 lanes = 64 arrives).
        if (lane < 16) {
          plan.kv_mask[s][w * 16 + lane] = cur_mask;
          plan.bar_k_ready_nope[s].arrive();
        }

        // 4. Zero-bank-conflict 4-tokens-per-warp NoPE cp.async (staggered by warp, <= 40 regs).
        bf16* sK_nope = plan.work.mainloop.k[s].nope.data();
#pragma unroll 1
        for (int gi = 0; gi < 4; ++gi) {
          const int g = (gi + w) & 3;
          const int r = g * 4 + tok_in_4;  // 0..15 within warp's 16 tokens
          const int32_t tok_i = __shfl_sync(0xffffffffu, cur_tok, r);
          const uint32_t m_u32 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(cur_mask), r);
          const bool valid = (m_u32 != 0u);
          const int sw_col = col_64 ^ ((r & 7) << 3);
          const bf16* g_ptr = gKV_col + static_cast<int64_t>(tok_i) * kv_row_stride;
          bf16* s_ptr = sK_nope + (w * 16 + r) * 64 + sw_col;
          CUTE_UNROLL
          for (int t = 0; t < 8; ++t) {
            cp_async_cg_l2_128B(g_ptr + t * 64, s_ptr + t * (B_K * 64), valid);
          }
        }
        cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&plan.bar_k_ready_nope[s]));

        // 5. D_QK == 576: Zero-bank-conflict 4-tokens-per-warp RoPE cp.async.
        if constexpr (D_QK == 576) {
          bf16* sK_rope = plan.work.mainloop.k[s].rope.data();
          const bf16* gKV_rope_col = gKV + 512 + col_64;
#pragma unroll 1
          for (int gi = 0; gi < 4; ++gi) {
            const int g = (gi + w) & 3;
            const int r = g * 4 + tok_in_4;
            const int32_t tok_i = __shfl_sync(0xffffffffu, cur_tok, r);
            const uint32_t m_u32 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(cur_mask), r);
            const int sw_col = col_64 ^ ((r & 7) << 3);
            cp_async_cg_l2_128B(
                gKV_rope_col + static_cast<int64_t>(tok_i) * kv_row_stride,
                sK_rope + (w * 16 + r) * 64 + sw_col,
                m_u32 != 0u);
          }
          cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&plan.bar_k_ready_rope[s]));
        }

        cur_tok = next_tok;
        cur_mask = next_mask;
      }
    }
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("sparse_mla_bf16_union_verify_sm90 only supports sm_90");
    }
#endif
  }

  static void run(
      const SparseMlaBf16UnionVerifyParams& params,
      DLDevice device,
      cudaStream_t stream) {
    auto kernel = &sparse_mla_bf16_union_verify_sm90_kernel<SparseMlaBf16UnionVerifyKernel<D_QK>>;
    constexpr size_t smem_size = sizeof(SharedStorage);
    sglang::host::runtime::set_max_dynamic_smem_per_device<
        sparse_mla_bf16_union_verify_sm90_kernel<SparseMlaBf16UnionVerifyKernel<D_QK>>>(
        device, smem_size);

    const dim3 grid(static_cast<uint32_t>(params.bs), static_cast<uint32_t>(params.num_splits), 1u);
    sglang::host::LaunchKernel(grid, NUM_THREADS, stream, smem_size)
        .config({.cluster_dim = dim3(1, 1, 1)})(kernel, params);
  }
};

template <typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1) sparse_mla_bf16_union_verify_sm90_kernel(
    __grid_constant__ const SparseMlaBf16UnionVerifyParams params) {
  Kernel::devfunc(params);
}

template <int D_QK>
void run_sparse_mla_bf16_union_verify_kernel(
    const SparseMlaBf16UnionVerifyParams& params,
    DLDevice device,
    cudaStream_t stream) {
  SparseMlaBf16UnionVerifyKernel<D_QK>::run(params, device, stream);
}

// ============================================================================
// Kernel 3: L2-Resident Split-K Combine (FP32 -> BF16 [BS * 4, 8, 512])
// ============================================================================

__global__ void __launch_bounds__(128) sparse_mla_verify_splitk_combine_kernel(
    const float* __restrict__ o_partial,    // [BS, S, 32, 512]
    const float* __restrict__ lse_partial,  // [BS, S, 32] (base-2 LSE, -INFINITY on empty splits)
    bf16* __restrict__ out,                 // [BS * 4, 8, 512]
    const int num_splits) {
  const int req = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);  // 0..31: tok = row >> 3, head = row & 7
  const int tid = static_cast<int>(threadIdx.x); // 0..127: d = tid * 4 .. tid * 4 + 3

  const float* lse_base = lse_partial + static_cast<int64_t>(req) * num_splits * 32 + row;

  // Output pointer: out[req * 4 + tok, head, tid * 4 .. tid * 4 + 3]
  // Since out is contiguous [BS * 4, 8, 512], (req * 4 + tok) * 8 + head == req * 32 + row!
  uint2* out_u2 = reinterpret_cast<uint2*>(out + (static_cast<int64_t>(req) * 32 + row) * 512) + tid;
  const float4* o_base = reinterpret_cast<const float4*>(
      o_partial + (static_cast<int64_t>(req) * num_splits * 32 + row) * 512) + tid;
  constexpr int64_t kSplitStrideF4 = 32 * 128;

  __shared__ float s_w[64];
  __shared__ float s_warp_max[2];
  __shared__ float s_warp_sum[2];
  __shared__ int s_all_empty;

  if (num_splits <= 64) {

    if (num_splits <= 32) {
      // Single-warp parallel LSE load + warp-shuffle max/sum + normalized weight publish (1 barrier).
      if (tid < 32) {
        const float lse = (tid < num_splits) ? __ldg(lse_base + tid * 32) : -INFINITY;
        float m_max = lse;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
          m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, offset));
        }
        const float w = (tid < num_splits && lse != -INFINITY) ? exp2f(lse - m_max) : 0.0f;
        float denom = w;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
          denom += __shfl_xor_sync(0xffffffffu, denom, offset);
        }
        if (tid < num_splits) {
          s_w[tid] = (denom > 0.0f) ? (w / denom) : 0.0f;
        }
        if (tid == 0) {
          s_all_empty = (m_max == -INFINITY) ? 1 : 0;
        }
      }
      __syncthreads();
    } else {
      // Two-warp parallel LSE load + warp-shuffle reduction for 33..64 splits.
      const int warp = tid >> 5;
      const int lane = tid & 31;
      float lse = -INFINITY;
      if (tid < 64) {
        lse = (tid < num_splits) ? __ldg(lse_base + tid * 32) : -INFINITY;
        float wmax = lse;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
          wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, offset));
        }
        if (lane == 0) {
          s_warp_max[warp] = wmax;
        }
      }
      __syncthreads();
      if (tid < 64) {
        const float m_max = fmaxf(s_warp_max[0], s_warp_max[1]);
        const float w = (tid < num_splits && lse != -INFINITY) ? exp2f(lse - m_max) : 0.0f;
        float wsum = w;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
          wsum += __shfl_xor_sync(0xffffffffu, wsum, offset);
        }
        if (lane == 0) {
          s_warp_sum[warp] = wsum;
        }
        s_w[tid] = w;
        if (tid == 0) {
          s_all_empty = (m_max == -INFINITY) ? 1 : 0;
        }
      }
      __syncthreads();
      if (tid < num_splits) {
        const float denom = s_warp_sum[0] + s_warp_sum[1];
        s_w[tid] = (denom > 0.0f) ? (s_w[tid] / denom) : 0.0f;
      }
      __syncthreads();
    }

    if (s_all_empty) {
      // All splits empty/masked for this (req, tok, head): emit exact 0.0 (never NaN).
      *out_u2 = make_uint2(0u, 0u);
      return;
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int s = 0;
    for (; s + 3 < num_splits; s += 4) {
      const float w0 = s_w[s + 0];
      const float w1 = s_w[s + 1];
      const float w2 = s_w[s + 2];
      const float w3 = s_w[s + 3];
      if (w0 != 0.0f && w1 != 0.0f && w2 != 0.0f && w3 != 0.0f) {
        const float4 ov0 = __ldg(o_base + static_cast<int64_t>(s + 0) * kSplitStrideF4);
        const float4 ov1 = __ldg(o_base + static_cast<int64_t>(s + 1) * kSplitStrideF4);
        const float4 ov2 = __ldg(o_base + static_cast<int64_t>(s + 2) * kSplitStrideF4);
        const float4 ov3 = __ldg(o_base + static_cast<int64_t>(s + 3) * kSplitStrideF4);
        acc.x = fmaf(w0, ov0.x, acc.x);
        acc.y = fmaf(w0, ov0.y, acc.y);
        acc.z = fmaf(w0, ov0.z, acc.z);
        acc.w = fmaf(w0, ov0.w, acc.w);
        acc.x = fmaf(w1, ov1.x, acc.x);
        acc.y = fmaf(w1, ov1.y, acc.y);
        acc.z = fmaf(w1, ov1.z, acc.z);
        acc.w = fmaf(w1, ov1.w, acc.w);
        acc.x = fmaf(w2, ov2.x, acc.x);
        acc.y = fmaf(w2, ov2.y, acc.y);
        acc.z = fmaf(w2, ov2.z, acc.z);
        acc.w = fmaf(w2, ov2.w, acc.w);
        acc.x = fmaf(w3, ov3.x, acc.x);
        acc.y = fmaf(w3, ov3.y, acc.y);
        acc.z = fmaf(w3, ov3.z, acc.z);
        acc.w = fmaf(w3, ov3.w, acc.w);
      } else {
        if (w0 != 0.0f) {
          const float4 ov = __ldg(o_base + static_cast<int64_t>(s + 0) * kSplitStrideF4);
          acc.x = fmaf(w0, ov.x, acc.x);
          acc.y = fmaf(w0, ov.y, acc.y);
          acc.z = fmaf(w0, ov.z, acc.z);
          acc.w = fmaf(w0, ov.w, acc.w);
        }
        if (w1 != 0.0f) {
          const float4 ov = __ldg(o_base + static_cast<int64_t>(s + 1) * kSplitStrideF4);
          acc.x = fmaf(w1, ov.x, acc.x);
          acc.y = fmaf(w1, ov.y, acc.y);
          acc.z = fmaf(w1, ov.z, acc.z);
          acc.w = fmaf(w1, ov.w, acc.w);
        }
        if (w2 != 0.0f) {
          const float4 ov = __ldg(o_base + static_cast<int64_t>(s + 2) * kSplitStrideF4);
          acc.x = fmaf(w2, ov.x, acc.x);
          acc.y = fmaf(w2, ov.y, acc.y);
          acc.z = fmaf(w2, ov.z, acc.z);
          acc.w = fmaf(w2, ov.w, acc.w);
        }
        if (w3 != 0.0f) {
          const float4 ov = __ldg(o_base + static_cast<int64_t>(s + 3) * kSplitStrideF4);
          acc.x = fmaf(w3, ov.x, acc.x);
          acc.y = fmaf(w3, ov.y, acc.y);
          acc.z = fmaf(w3, ov.z, acc.z);
          acc.w = fmaf(w3, ov.w, acc.w);
        }
      }
    }
    for (; s < num_splits; ++s) {
      const float w = s_w[s];
      if (w != 0.0f) {
        const float4 ov = __ldg(o_base + static_cast<int64_t>(s) * kSplitStrideF4);
        acc.x = fmaf(w, ov.x, acc.x);
        acc.y = fmaf(w, ov.y, acc.y);
        acc.z = fmaf(w, ov.z, acc.z);
        acc.w = fmaf(w, ov.w, acc.w);
      }
    }

    const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(acc.x, acc.y));
    const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(acc.z, acc.w));
    *out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    return;
  }

  // Safe fallback for num_splits > 64.
  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float v = __ldg(lse_base + s * 32);
    m_max = (v > m_max) ? v : m_max;
  }

  if (m_max == -INFINITY) {
    *out_u2 = make_uint2(0u, 0u);
    return;
  }

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float denom = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float lse_s = __ldg(lse_base + s * 32);
    if (lse_s == -INFINITY) continue;
    const float w = exp2f(lse_s - m_max);
    denom += w;
    const float4 ov = __ldg(o_base + static_cast<int64_t>(s) * kSplitStrideF4);
    acc.x = fmaf(w, ov.x, acc.x);
    acc.y = fmaf(w, ov.y, acc.y);
    acc.z = fmaf(w, ov.z, acc.z);
    acc.w = fmaf(w, ov.w, acc.w);
  }

  const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(acc.x * inv_d, acc.y * inv_d));
  const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(acc.z * inv_d, acc.w * inv_d));
  *out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
}

inline void run_sparse_mla_verify_splitk_combine(
    const float* o_partial,
    const float* lse_partial,
    bf16* out,
    int bs,
    int num_splits,
    cudaStream_t stream) {
  if (bs == 0) return;
  const dim3 grid(static_cast<uint32_t>(bs), 32u, 1u);
  sglang::host::LaunchKernel(grid, 128u, stream)(
      sparse_mla_verify_splitk_combine_kernel, o_partial, lse_partial, out, num_splits);
}

}  // namespace bf16_verify
}  // namespace sm90
