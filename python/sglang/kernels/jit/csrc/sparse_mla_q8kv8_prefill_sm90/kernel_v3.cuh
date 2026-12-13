/* Copyright 2025 SGLang Team. All Rights Reserved.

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

// V3 SM90 FP8 Native Q8KV8 Union-8 Sparse MLA Prefill Kernel.
//
// Key architectural upgrades over V2 (kernel.cuh), driven by H200 NCU profiling:
//   1. 3-stage SW128 K ring buffer (k[0..2]) with split NoPE (4x 64x128 SW128)
//      + RoPE (1x 64x64 SW64 for D_QK=576) and epilogue unioned over mainloop SMEM.
//   2. Pure streaming DMA producer (WG2, 40 regs): 1-token-per-warp coalesced
//      512B (4x 128B full-wavefront) cp.async into SW128 NoPE, zero V-transpose,
//      zero cp.async.wait_group, zero bar.sync.
//   3. Consumer-owned SW128 -> SW64 V-transpose (WG0 cols 0..255, WG1 cols 256..511)
//      into private vt_wg0[2] / vt_wg1[2] halves, overlapped with QK_nope and Local PV.
//   4. Symmetric WG0/WG1 mainloop with parity double-buffered s[2][2] & sM[2][2][32],
//      collapsing 7 cross-WG NamedBarriers per 2-block iteration down to 1
//      (p_exchange_ready), with exact max reconciliation and FIFO WGMMA overlap.
//   5. Cooperative WG0+WG1 Q prologue (both fused BF16->FP8 and pre-quantized FP8).

#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include "config.h"
#include "helpers.h"
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

using namespace cute;

#include "dense_fp8_transpose_v.h"
#include "dense_fp8_utils.h"

namespace sm90 {
namespace fwd_v3 {

__device__ __forceinline__ void cp_async_cg_l2_256B(const void* src, void* dst, bool pred) {
  const uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
      :: "r"(dst_addr), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ uint32_t bf16x4_to_fp8x4(uint32_t b01, uint32_t b23) {
  const float2 f01 = __bfloat1622float2(__halves2bfloat162(
      __ushort_as_bfloat16(static_cast<unsigned short>(b01 & 0xffffu)),
      __ushort_as_bfloat16(static_cast<unsigned short>(b01 >> 16))));
  const float2 f23 = __bfloat1622float2(__halves2bfloat162(
      __ushort_as_bfloat16(static_cast<unsigned short>(b23 & 0xffffu)),
      __ushort_as_bfloat16(static_cast<unsigned short>(b23 >> 16))));
  const uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
  const uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
  return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
  const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(a));
  const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(b));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <int D>
struct QStorageV3;

template <>
struct alignas(128) QStorageV3<576> {
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 512> nope;  // 32,768 B
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 64> rope;   //  4,096 B
};  // 36,864 B (exact multiple of 4096 B)

template <>
struct alignas(128) QStorageV3<512> {
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 512> nope;  // 32,768 B
};  // 32,768 B (exact multiple of 4096 B)

template <int D>
struct KSlotV3;

template <>
struct alignas(128) KSlotV3<576> {
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 512> nope;  // 32,768 B
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 64> rope;   //  4,096 B
};  // 36,864 B (exact multiple of 4096 B)

template <>
struct alignas(128) KSlotV3<512> {
  alignas(128) array_aligned<cutlass::float_e4m3_t, 64 * 512> nope;  // 32,768 B
};  // 32,768 B (exact multiple of 4096 B)

template <typename Kernel, typename TMAParamsT>
__global__ void sparse_mla_q8kv8_prefill_v3_kernel(
    __grid_constant__ const SparseMlaQ8Kv8PrefillParams params, __grid_constant__ const TMAParamsT tma_params);

template <int D_QK>
struct SparseMlaQ8Kv8PrefillKernelV3 {
  static_assert(D_QK == 512 || D_QK == 576, "V3 kernel only supports D_QK == 512 or D_QK == 576");

  static constexpr int D_Q = D_QK;
  static constexpr int D_K = D_QK;
  static constexpr int D_V = 512;

  static constexpr int B_H = 64;
  static constexpr int B_TOPK = 64;
  static constexpr int NUM_THREADS = 128 * 3;
  static constexpr float MAX_INIT_VAL = -1e30f;

  using fp8_t = cutlass::float_e4m3_t;

  // SM90 allows up to 8 user NamedBarriers (IDs 0..7). V3 uses 6 with zero temporal aliasing.
  enum NamedBarriers : uint32_t {
    q_load_done = 0,       // Pre-loop (256 = WG0 + WG1): cooperative Q load/quant complete
    p_exchange_ready = 1,  // In-loop (256 = WG0 + WG1): SINGLE cross-WG barrier per 2 blocks
    wg0_sync = 2,          // Self-only (128 = WG0): post-STSM fence before PV / TMA store
    wg1_sync = 3,          // Self-only (128 = WG1): post-STSM fence before PV / TMA store / bulk S2G
    epilogue_enter = 4,    // Post-loop (256 = WG0 + WG1): ensures mainloop/WG2 done before epilogue union
    sL_ready = 5,          // Post-loop (256 = WG0 + WG1): reduce_L exchange
  };

  // ========================================================================
  // SMEM Layouts
  // ========================================================================
  // NoPE Q/K: 4 tiles of (64, 128) SW128 (full 128B cache-line / SMEM wavefronts)
  using SmemLayoutQ_NoPE_Tile = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<fp8_t>{}, Shape<Int<B_H>, _128>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));
  using SmemLayoutK_NoPE_Tile = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<fp8_t>{}, Shape<Int<B_TOPK>, _128>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // RoPE Q/K (D_QK == 576): 1 tile of (64, 64) SW64
  using SmemLayoutQ_RoPE = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<B_H>, _64>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));
  using SmemLayoutK_RoPE = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<B_TOPK>, _64>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // Consumer-private Vt half: (256, 64) SW64 (4 tiles of 64x64)
  template <int NUM_TILES>
  using SmemLayoutVtTiles_FP8 = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<64 * NUM_TILES>, Int<B_TOPK>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));
  using SmemLayoutHalfVt = SmemLayoutVtTiles_FP8<D_V / 64 / 2>;  // (256, 64) fp8 = 16,384 B

  // SW128 -> SW64 V-transpose source layout for a single (64, 128) SW128 tile divided into 2x (64, 64) halves.
  // Reuses SmemTransposeFp8_64x64's bank-conflict-free LDSM_T + __byte_perm + STSM_N.
  using SmemLayoutV128 = decltype(tile_to_shape(
      GMMA::Layout_K_SW128_Atom<fp8_t>{}, Shape<Int<B_TOPK>, _128>{}, Step<_1, _2>{}));
  using SmemLayoutDivideV128 = decltype(tiled_divide(SmemLayoutV128{}, Shape<_64, _64>{}));
  using SmemShapeLDSM = Shape<Shape<_8, _8>, Shape<_16, _4>>;
  using FactoringShapeV128 = decltype(make_shape(
      SmemShapeLDSM{}, shape<1>(SmemLayoutDivideV128{}), shape<2>(SmemLayoutDivideV128{})));
  using SmemLayoutTransposeV128 = decltype(composition(SmemLayoutDivideV128{}, make_layout(FactoringShapeV128{})));

  using SmemTransposeV = SmemTransposeFp8_64x64<B_TOPK, D_V>;

  // BF16 output O: (64, 512) SW128 (8 tiles of 64x64 bf16 = 65,536 B)
  template <int NUM_TILES>
  using SmemLayoutOTiles = decltype(coalesce(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<B_H>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));
  using SmemLayoutO = SmemLayoutOTiles<D_V / 64>;

  // ========================================================================
  // FP8 GMMA Atoms (SM90 native E4M3, k=32)
  // ========================================================================
  using TiledMMA_QK = decltype(make_tiled_mma(GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMMA_PV_LocalP =
      decltype(make_tiled_mma(GMMA::MMA_64x256x32_F32E4M3E4M3_RS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));

  // ========================================================================
  // Shared Memory Plan V3 (<= 232,448 B SM90 opt-in limit)
  //   D_QK=576: 36,864 (q) + 192,512 (work.mainloop) + 1,288 (meta) = 230,664 B -> 230,784 B aligned
  //   D_QK=512: 32,768 (q) + 180,224 (work.mainloop) + 1,288 (meta) = 214,280 B -> 214,400 B aligned
  // ========================================================================
  struct SharedMemoryPlanV3 {
    QStorageV3<D_QK> q;

    union {
      struct {
        KSlotV3<D_QK> k[3];                                                       // 110,592 B (D=576) / 98,304 B (D=512)
        alignas(128) array_aligned<fp8_t, cosize_v<SmemLayoutHalfVt>> vt_wg0[2];  // 32,768 B ([0]=local, [1]=remote)
        alignas(128) array_aligned<fp8_t, cosize_v<SmemLayoutHalfVt>> vt_wg1[2];  // 32,768 B ([0]=local, [1]=remote)
        alignas(128) array_aligned<uint4, 2 * 128> s[2][2];                       // 16,384 B (s[par][wg], parity double-buffered)
      } mainloop;

      struct {
        alignas(128) array_aligned<bf16, cosize_v<SmemLayoutO>> o;  // 65,536 B
        alignas(16) float2 sL[64];                                  //    512 B
        alignas(16) float final_max_logits[64];                     //    256 B
        alignas(16) float final_lse[64];                            //    256 B
      } epilogue;
    } work;

    // Always-live metadata (1,288 B):
    alignas(16) uint8_t kv_mask[3][B_TOPK];         //   192 B (indexed by ring slot s in 0..2)
    alignas(16) float2 sM[2][2][32];                // 1,024 B (sM[par][wg][tid/4], parity double-buffered)
    alignas(8) transac_bar_t bar_k_ready_nope[3];   //    24 B (init: 128 cp.async + 64 generic kv_mask)
    alignas(8) transac_bar_t bar_k_ready_rope[3];   //    24 B (init: 128 cp.async, D_QK == 576 only)
    alignas(8) transac_bar_t bar_k_free[3];         //    24 B (init: 256 = 128 WG0 + 128 WG1)
  };

  static_assert(sizeof(QStorageV3<D_QK>) % 1024 == 0, "QStorageV3 must be 1024B-aligned for SW128");
  static_assert(sizeof(KSlotV3<D_QK>) % 1024 == 0, "KSlotV3 must be 1024B-aligned for SW128");
  static_assert(
      sizeof(SharedMemoryPlanV3) <= 232448, "SharedMemoryPlanV3 exceeds SM90 227 KiB (232,448 B) opt-in SMEM limit");

  struct TmaParams_t {
    CUtensorMap tensor_map_O;
  };

  // ========================================================================
  // Symmetric Consumer Warpgroup Implementation (WG_ID in {0, 1})
  // ========================================================================
  template <int WG_ID, typename TMAParamType>
  static __device__ __forceinline__ void run_consumer(
      const SparseMlaQ8Kv8PrefillParams& params,
      const TMAParamType& tma_params,
      SharedMemoryPlanV3& plan,
      int s_q_idx,
      int q_h_idx,
      int idx_in_warpgroup,
      int num_topk_blocks,
      float kv_scale,
      float qk_combined_scale_div_log2) {
    constexpr uint32_t WG_SELF_SYNC = (WG_ID == 0) ? NamedBarriers::wg0_sync : NamedBarriers::wg1_sync;
    constexpr int V_TILE_START = WG_ID * 2;
    constexpr int V_TILE_END = V_TILE_START + 2;

    // --------------------------------------------------------
    // Cooperative Q Prologue: WG0 loads rows 0..31, WG1 loads rows 32..63
    // --------------------------------------------------------
    {
      const int w = idx_in_warpgroup >> 5;     // 0..3
      const int lane = idx_in_warpgroup & 31;  // 0..31
      const int tile_128 = lane >> 3;          // 0..3
      const int col_128 = (lane & 7) * 16;     // 0, 16, ..., 112
      const int g_col = lane * 16;             // 0, 16, ..., 496
      const int row_base = WG_ID * 32 + w * 8;

      if (params.q_nope_bf16 != nullptr) {
        // Fused BF16 (q_nope, optional q_rope) -> FP8 E4M3 SMEM prologue.
        // All 8 rows owned by warp w belong to the same token tok_in_g = WG_ID * 4 + w, heads 0..7.
        const int tok_in_g = WG_ID * 4 + w;
        const int global_t = s_q_idx * 8 + tok_in_g;
        const bool valid_tok = global_t < params.real_num_tokens;
        const cutlass::bfloat16_t* tok_nope = params.q_nope_bf16 + global_t * params.stride_q_nope_t;

        fp8_t* sQ_nope_base = plan.q.nope.data() + tile_128 * (B_H * 128) + row_base * 128;
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          uint4 out_fp8 = make_uint4(0u, 0u, 0u, 0u);
          if (valid_tok) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(tok_nope + r * params.stride_q_nope_h + g_col);
            const uint4 lo = __ldg(src_u4);
            const uint4 hi = __ldg(src_u4 + 1);
            out_fp8 = make_uint4(
                bf16x4_to_fp8x4(lo.x, lo.y),
                bf16x4_to_fp8x4(lo.z, lo.w),
                bf16x4_to_fp8x4(hi.x, hi.y),
                bf16x4_to_fp8x4(hi.z, hi.w));
          }
          const int sw_col = col_128 ^ (r << 4);
          *reinterpret_cast<uint4*>(sQ_nope_base + r * 128 + sw_col) = out_fp8;
        }

        if constexpr (D_QK == 576) {
          const int rope_row_in_8 = lane >> 2;   // 0..7 (head_in_g)
          const int rope_col = (lane & 3) * 16;  // 0, 16, 32, 48
          uint4 out_fp8 = make_uint4(0u, 0u, 0u, 0u);
          if (valid_tok) {
            const cutlass::bfloat16_t* src_bf16 =
                (params.q_rope_bf16 != nullptr)
                    ? (params.q_rope_bf16 + global_t * params.stride_q_rope_t +
                       rope_row_in_8 * params.stride_q_rope_h + rope_col)
                    : (tok_nope + rope_row_in_8 * params.stride_q_nope_h + 512 + rope_col);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(src_bf16);
            const uint4 lo = __ldg(src_u4);
            const uint4 hi = __ldg(src_u4 + 1);
            out_fp8 = make_uint4(
                bf16x4_to_fp8x4(lo.x, lo.y),
                bf16x4_to_fp8x4(lo.z, lo.w),
                bf16x4_to_fp8x4(hi.x, hi.y),
                bf16x4_to_fp8x4(hi.z, hi.w));
          }
          const int sw_col = rope_col ^ (((rope_row_in_8 >> 1) & 3) << 4);
          *reinterpret_cast<uint4*>(plan.q.rope.data() + (row_base + rope_row_in_8) * 64 + sw_col) = out_fp8;
        }
      } else {
        // Pre-quantized FP8 Q [NG, 64, D_QK] -> SW128 NoPE (+ SW64 RoPE) via coalesced cp.async
        const fp8_t* gQ = reinterpret_cast<const fp8_t*>(params.q) + s_q_idx * (int64_t)params.stride_q_s_q +
                          q_h_idx * B_H * (int64_t)params.stride_q_h_q;

        fp8_t* sQ_nope_base = plan.q.nope.data() + tile_128 * (B_H * 128) + row_base * 128;
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          const int row = row_base + r;
          const int sw_col = col_128 ^ (r << 4);
          cp_async_cg_l2_256B(
              gQ + row * (int64_t)params.stride_q_h_q + g_col,
              sQ_nope_base + r * 128 + sw_col,
              true);
        }

        if constexpr (D_QK == 576) {
          const int rope_row_in_8 = lane >> 2;
          const int rope_col = (lane & 3) * 16;
          const int row = row_base + rope_row_in_8;
          const int sw_col = rope_col ^ (((rope_row_in_8 >> 1) & 3) << 4);
          cp_async_cg_l2_256B(
              gQ + row * (int64_t)params.stride_q_h_q + 512 + rope_col,
              plan.q.rope.data() + row * 64 + sw_col,
              true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
      }
    }
    fence_view_async_shared();
    NamedBarrier::arrive_and_wait(256, NamedBarriers::q_load_done);

    // --------------------------------------------------------
    // Register Fragments & Consumer-Private Transpose Helpers
    // --------------------------------------------------------
    float rM[2] = {MAX_INIT_VAL, MAX_INIT_VAL};
    float rL[2] = {0.0f, 0.0f};
    Tensor rO = partition_fragment_C(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<D_V / 2>>{});
    Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{});
    cute::fill(rO, 0.0f);

    using rP_fp8_layout_t = decltype(flash::convert_layout_acc_Aregs<TiledMMA_PV_LocalP>(
        partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{}).layout()));
    Tensor rP_fp8_local = make_tensor<fp8_t>(rP_fp8_layout_t{});

    SmemTransposeV smem_transpose_v;
    int stsm_off0, stsm_off1;
    SmemTransposeV::compute_stsm_offsets(idx_in_warpgroup, stsm_off0, stsm_off1);

    fp8_t* const vt_loc_ptr = (WG_ID == 0) ? plan.work.mainloop.vt_wg0[0].data() : plan.work.mainloop.vt_wg1[0].data();
    fp8_t* const vt_rem_ptr = (WG_ID == 0) ? plan.work.mainloop.vt_wg0[1].data() : plan.work.mainloop.vt_wg1[1].data();
    Tensor sVt_loc = make_tensor(make_smem_ptr(vt_loc_ptr), SmemLayoutHalfVt{});
    Tensor sVt_rem = make_tensor(make_smem_ptr(vt_rem_ptr), SmemLayoutHalfVt{});

    // Precompute per-thread Union-8 token ownership bits for mask_rP
    const uint8_t tok_bit0 = static_cast<uint8_t>(1u << (get_AorC_row_idx(0, idx_in_warpgroup) >> 3));
    const uint8_t tok_bit1 = static_cast<uint8_t>(1u << (get_AorC_row_idx(1, idx_in_warpgroup) >> 3));
    const int lane_col = (idx_in_warpgroup % 4) * 2;

    // --------------------------------------------------------
    // Core Sub-Operations
    // --------------------------------------------------------
    auto qkt_gemm_nope = [&](int slot_idx) __attribute__((always_inline)) {
      TiledMMA_QK tiled_mma_QK;
      fp8_t* k_nope_base = plan.work.mainloop.k[slot_idx].nope.data();
      CUTE_UNROLL
      for (int t = 0; t < 4; ++t) {
        Tensor sQ_tile = make_tensor(make_smem_ptr(plan.q.nope.data() + t * (B_H * 128)), SmemLayoutQ_NoPE_Tile{});
        Tensor sK_tile = make_tensor(make_smem_ptr(k_nope_base + t * (B_TOPK * 128)), SmemLayoutK_NoPE_Tile{});
        gemm_ss(t == 0, tiled_mma_QK, sQ_tile, sK_tile, rP, idx_in_warpgroup);
      }
      warpgroup_commit_batch();
    };

    auto qkt_gemm_rope = [&](int slot_idx) __attribute__((always_inline)) {
      if constexpr (D_QK == 576) {
        TiledMMA_QK tiled_mma_QK;
        Tensor sQ_rope = make_tensor(make_smem_ptr(plan.q.rope.data()), SmemLayoutQ_RoPE{});
        Tensor sK_rope = make_tensor(make_smem_ptr(plan.work.mainloop.k[slot_idx].rope.data()), SmemLayoutK_RoPE{});
        gemm_ss(false, tiled_mma_QK, sQ_rope, sK_rope, rP, idx_in_warpgroup);
        warpgroup_commit_batch();
      }
    };

    auto transpose_v_half = [&](int slot_idx, fp8_t* vt_dst) __attribute__((always_inline)) {
      fp8_t* k_nope_base = plan.work.mainloop.k[slot_idx].nope.data();
      CUTE_UNROLL
      for (int t = V_TILE_START; t < V_TILE_END; ++t) {
        Tensor sV_tile = as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(k_nope_base + t * (B_TOPK * 128)), SmemLayoutTransposeV128{}));
        const int out_pair = (t - V_TILE_START) * 2;
        smem_transpose_v.transpose_pair_bcf(
            flatten(sV_tile(_, 0, 0)),
            vt_dst + out_pair * (64 * 64),
            flatten(sV_tile(_, 0, 1)),
            vt_dst + (out_pair + 1) * (64 * 64),
            stsm_off0,
            stsm_off1);
      }
      asm volatile("" ::: "memory");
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

    auto save_rP_fp8_to_sS = [&](uint4* sS_data) __attribute__((always_inline)) {
      auto rP_u32 = recast<uint32_t>(rP_fp8_local);
      sS_data[idx_in_warpgroup] = make_uint4(rP_u32(0), rP_u32(1), rP_u32(2), rP_u32(3));
      sS_data[128 + idx_in_warpgroup] = make_uint4(rP_u32(4), rP_u32(5), rP_u32(6), rP_u32(7));
    };

    auto load_sS_to_rP = [&](const uint4* sS_data) __attribute__((always_inline)) {
      auto rP_u32 = recast<uint32_t>(rP_fp8_local);
      const uint4 v0 = sS_data[idx_in_warpgroup];
      const uint4 v1 = sS_data[128 + idx_in_warpgroup];
      rP_u32(0) = v0.x;
      rP_u32(1) = v0.y;
      rP_u32(2) = v0.z;
      rP_u32(3) = v0.w;
      rP_u32(4) = v1.x;
      rP_u32(5) = v1.y;
      rP_u32(6) = v1.z;
      rP_u32(7) = v1.w;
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

    auto apply_peer_post_scale = [&](const float (&ps)[2]) __attribute__((always_inline)) {
      if (ps[0] != 1.0f) rescale_rO_row(0, ps[0]);
      if (ps[1] != 1.0f) rescale_rO_row(1, ps[1]);
    };

    // Independent local softmax: computes m_self = max(rM, max(S_self)), rescales rO & rL,
    // updates rM = m_self, publishes sM[par][WG_ID] & s[par][WG_ID], converts rP -> rP_fp8_local.
    auto online_softmax_local = [&](int par) __attribute__((always_inline)) {
      const float scale = qk_combined_scale_div_log2;
      float new_max_0, new_max_1;
      CUTE_UNROLL
      for (int row_idx = 0; row_idx < 2; ++row_idx) {
        float cur_max = -INFINITY;
        CUTE_UNROLL
        for (int i = row_idx * 2; i < size(rP); i += 4) {
          cur_max = max(cur_max, max(rP(i), rP(i + 1)));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 2));
        cur_max *= scale;

        const float new_m = max(rM[row_idx], cur_max);
        if (row_idx == 0) {
          new_max_0 = new_m;
        } else {
          new_max_1 = new_m;
        }
        const float scale_for_o = exp2f(rM[row_idx] - new_m);
        if (scale_for_o != 1.0f) {
          rescale_rO_row(row_idx, scale_for_o);
        }
        const float neg_new_m = -new_m;
        float cur_sum = 0.0f;
        CUTE_UNROLL
        for (int i = row_idx * 2; i < size(rP); i += 4) {
          const float p0 = exp2f(fmaf(rP(i), scale, neg_new_m));
          const float p1 = exp2f(fmaf(rP(i + 1), scale, neg_new_m));
          rP(i) = p0;
          rP(i + 1) = p1;
          cur_sum += p0 + p1;
        }
        rL[row_idx] = fmaf(rL[row_idx], scale_for_o, cur_sum);
      }
      __syncwarp();
      if (idx_in_warpgroup % 4 == 0) {
        plan.sM[par][WG_ID][idx_in_warpgroup / 4] = make_float2(new_max_0, new_max_1);
      }
      rM[0] = new_max_0;
      rM[1] = new_max_1;

      flash::permute_Cregs_fp8(rP);
      Tensor rP_acc = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<TiledMMA_PV_LocalP>(rP.layout()));
      flash::convert_type_out(rP_acc, rP_fp8_local);
      save_rP_fp8_to_sS(plan.work.mainloop.s[par][WG_ID].data());
    };

    // --------------------------------------------------------
    // Prologue: Prepare first self block (b = WG_ID, slot = WG_ID, phase = 0)
    // --------------------------------------------------------
    if (num_topk_blocks > WG_ID) {
      constexpr int s_init = WG_ID;
      plan.bar_k_ready_nope[s_init].wait(0u);
      qkt_gemm_nope(s_init);
      transpose_v_half(s_init, vt_loc_ptr);
      if constexpr (D_QK == 576) {
        plan.bar_k_ready_rope[s_init].wait(0u);
        qkt_gemm_rope(s_init);
      }
      warpgroup_wait<0>();
      warpgroup_fence_operand(rP);
      mask_rP(s_init);
      plan.bar_k_free[s_init].arrive();
      fence_view_async_shared();
      NamedBarrier::arrive_and_wait(128, WG_SELF_SYNC);
    }

    // --------------------------------------------------------
    // Symmetric Main Loop (2 KV blocks per iteration)
    //   Exact (slot, phase) for any block b: m6 = b % 6 -> slot = m6 % 3, phase = (m6 >= 3).
    // --------------------------------------------------------
    int b0_m6 = 0;  // cycles 0 -> 2 -> 4 -> 0
    CUTE_NO_UNROLL
    for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
      const bool has_block1 = (block_idx + 1 < num_topk_blocks);
      const int par = (block_idx >> 1) & 1;
      const int s0 = (b0_m6 >= 3) ? (b0_m6 - 3) : b0_m6;
      const uint32_t ph0 = (b0_m6 >= 3) ? 1u : 0u;
      const int b1_m6 = b0_m6 + 1;  // in {1, 3, 5}
      const int s1 = (b1_m6 >= 3) ? (b1_m6 - 3) : b1_m6;
      const uint32_t ph1 = (b1_m6 >= 3) ? 1u : 0u;

      if (!has_block1) {
        // Final odd block: WG0 handles QK/softmax/Local-PV; WG1 handles Remote-PV only.
        if constexpr (WG_ID == 0) {
          online_softmax_local(par);
          gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt_loc, rO, idx_in_warpgroup);
          warpgroup_commit_batch();
          NamedBarrier::arrive_and_wait(256, NamedBarriers::p_exchange_ready);
          warpgroup_wait<0>();
          warpgroup_fence_operand(rO);
          warpgroup_fence_operand(rP_fp8_local);
        } else {
          plan.bar_k_ready_nope[s0].wait(ph0);
          transpose_v_half(s0, vt_rem_ptr);
          plan.bar_k_free[s0].arrive();
          fence_view_async_shared();
          NamedBarrier::arrive_and_wait(128, WG_SELF_SYNC);

          NamedBarrier::arrive_and_wait(256, NamedBarriers::p_exchange_ready);
          const float2 m_peer = plan.sM[par][0][idx_in_warpgroup / 4];
          const float sf0 = exp2f(rM[0] - m_peer.x);
          const float sf1 = exp2f(rM[1] - m_peer.y);
          if (sf0 != 1.0f) {
            rescale_rO_row(0, sf0);
            rL[0] *= sf0;
          }
          if (sf1 != 1.0f) {
            rescale_rO_row(1, sf1);
            rL[1] *= sf1;
          }
          rM[0] = m_peer.x;
          rM[1] = m_peer.y;

          load_sS_to_rP(plan.work.mainloop.s[par][0].data());
          gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt_rem, rO, idx_in_warpgroup);
          warpgroup_commit_batch();
          warpgroup_wait<0>();
          warpgroup_fence_operand(rO);
          warpgroup_fence_operand(rP_fp8_local);
        }
        break;
      }

      // Phase 2: Independent local softmax + Local PV (ZERO cross-WG wait!)
      online_softmax_local(par);
      gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt_loc, rO, idx_in_warpgroup);
      warpgroup_commit_batch();

      // Phase 3: Peer V-transpose overlapped with Local PV + SINGLE cross-WG barrier
      const int s_peer = (WG_ID == 0) ? s1 : s0;
      const uint32_t ph_peer = (WG_ID == 0) ? ph1 : ph0;
      plan.bar_k_ready_nope[s_peer].wait(ph_peer);
      transpose_v_half(s_peer, vt_rem_ptr);
      plan.bar_k_free[s_peer].arrive();
      fence_view_async_shared();
      NamedBarrier::arrive_and_wait(128, WG_SELF_SYNC);

      NamedBarrier::arrive_and_wait(256, NamedBarriers::p_exchange_ready);
      warpgroup_wait<0>();
      warpgroup_fence_operand(rO);
      warpgroup_fence_operand(rP_fp8_local);

      // Phase 4: Symmetric max reconciliation + Remote PV
      const float2 m_peer_f2 = plan.sM[par][1 - WG_ID][idx_in_warpgroup / 4];
      load_sS_to_rP(plan.work.mainloop.s[par][1 - WG_ID].data());

      float peer_post_scale[2] = {1.0f, 1.0f};
      auto rP_u32 = recast<uint32_t>(rP_fp8_local);
      CUTE_UNROLL
      for (int row = 0; row < 2; ++row) {
        const float m_self = rM[row];
        const float m_peer = (row == 0) ? m_peer_f2.x : m_peer_f2.y;
        if (m_peer > m_self) {
          // Peer frame is higher: rescale rO and rL down to m_peer; peer P is already in m_peer frame.
          const float sf = exp2f(m_self - m_peer);
          rescale_rO_row(row, sf);
          rL[row] *= sf;
          rM[row] = m_peer;
        } else if (m_peer < m_self) {
          // Self frame is higher: peer P is scaled by exp2(-m_peer) = exp2(-m_self) / ps.
          const float diff = m_peer - m_self;
          if (diff < -20.0f) {
            // exp2(diff) < 9.5e-7 (< 1e-3 BF16 ULP): zero peer P row -> zero overflow risk, zero rO scaling.
            rP_u32(row) = 0u;
            rP_u32(2 + row) = 0u;
            rP_u32(4 + row) = 0u;
            rP_u32(6 + row) = 0u;
          } else {
            const float ps = exp2f(diff);
            const float inv_ps = 1.0f / ps;
            rescale_rO_row(row, inv_ps);
            peer_post_scale[row] = ps;
          }
        }
      }

      gemm_rs(false, TiledMMA_PV_LocalP{}, rP_fp8_local, sVt_rem, rO, idx_in_warpgroup);
      warpgroup_commit_batch();

      // Phase 5: Loop-end FIFO WGMMA overlap with next self QK_nope + peer_post_scale + next Local V-transpose
      const int next_b0_m6 = (b0_m6 == 4) ? 0 : (b0_m6 + 2);
      const bool has_next_self = (block_idx + 2 + WG_ID < num_topk_blocks);
      if (has_next_self) {
        const int next_self_m6 = next_b0_m6 + WG_ID;  // in {0..5}
        const int s_next = (next_self_m6 >= 3) ? (next_self_m6 - 3) : next_self_m6;
        const uint32_t ph_next = (next_self_m6 >= 3) ? 1u : 0u;

        plan.bar_k_ready_nope[s_next].wait(ph_next);
        qkt_gemm_nope(s_next);  // batch #2 (writes rP)
        warpgroup_wait<1>();    // drains ONLY Remote PV (batch #1) while QK_nope runs!
        warpgroup_fence_operand(rO);
        warpgroup_fence_operand(rP_fp8_local);
        apply_peer_post_scale(peer_post_scale);

        // Overlapped next-iter Local V-transpose (vt_loc_ptr is free since Local PV drained in Phase 3)
        transpose_v_half(s_next, vt_loc_ptr);
        if constexpr (D_QK == 576) {
          plan.bar_k_ready_rope[s_next].wait(ph_next);
          qkt_gemm_rope(s_next);
        }
        warpgroup_wait<0>();
        warpgroup_fence_operand(rP);
        mask_rP(s_next);
        plan.bar_k_free[s_next].arrive();
        fence_view_async_shared();
        NamedBarrier::arrive_and_wait(128, WG_SELF_SYNC);
      } else {
        warpgroup_wait<0>();
        warpgroup_fence_operand(rO);
        warpgroup_fence_operand(rP_fp8_local);
        apply_peer_post_scale(peer_post_scale);
      }
      b0_m6 = next_b0_m6;
    }

    // --------------------------------------------------------
    // Epilogue (unioned over work.mainloop)
    // Ensure both WGs (and thus all WG2 cp.async) finished work.mainloop before touching work.epilogue!
    // --------------------------------------------------------
    NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_enter);

    // reduce_L
    rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 1);
    rL[0] += __shfl_xor_sync(0xffffffffu, rL[0], 2);
    rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 1);
    rL[1] += __shfl_xor_sync(0xffffffffu, rL[1], 2);
    if (idx_in_warpgroup % 4 == 0) {
      plan.work.epilogue.sL[threadIdx.x / 4] = make_float2(rL[0], rL[1]);
    }
    NamedBarrier::arrive_and_wait(256, NamedBarriers::sL_ready);
    const float2 peer_L = plan.work.epilogue.sL[(threadIdx.x / 4) ^ 32];
    rL[0] += peer_L.x;
    rL[1] += peer_L.y;

    // store_O via STSM + SM90 TMA 2D OOB-clamped store
    {
      const float scale_0 = (rL[0] == 0.0f) ? 0.0f : (kv_scale / rL[0]);
      const float scale_1 = (rL[1] == 0.0f) ? 0.0f : (kv_scale / rL[1]);

      Tensor sO_tile = make_tensor(
          make_smem_ptr(plan.work.epilogue.o.data() + WG_ID * B_H * (D_V / 2)), SmemLayoutOTiles<4>{});
      bf16* stsm_addrs[4];
      const int stsm_row = (idx_in_warpgroup / 32) * 16 + (idx_in_warpgroup % 16);
      CUTE_UNROLL
      for (int i = 0; i < 64 / 16; ++i) {
        stsm_addrs[i] = &sO_tile(stsm_row, (idx_in_warpgroup % 32 / 16 * 8) + 16 * i);
      }
      const bool s2g_pred = (idx_in_warpgroup == 0);

      warpgroup_wait<0>();
      warpgroup_fence_operand(rO);
      CUTE_UNROLL
      for (int tile_idx = 0; tile_idx < (D_V / 2) / 64; ++tile_idx) {
        constexpr int NUM_ELEMS_EACH_TILE = B_H * 64 / 128;
        CUTE_UNROLL
        for (int i = 0; i < 64 / 16; ++i) {
          const int base = tile_idx * NUM_ELEMS_EACH_TILE + i * 8;
          const uint32_t u0 = f32x2_to_bf16x2_u32(rO(base + 0) * scale_0, rO(base + 1) * scale_0);
          const uint32_t u1 = f32x2_to_bf16x2_u32(rO(base + 2) * scale_1, rO(base + 3) * scale_1);
          const uint32_t u2 = f32x2_to_bf16x2_u32(rO(base + 4) * scale_0, rO(base + 5) * scale_0);
          const uint32_t u3 = f32x2_to_bf16x2_u32(rO(base + 6) * scale_1, rO(base + 7) * scale_1);
          SM90_U32x4_STSM_N::copy(
              u0, u1, u2, u3, *reinterpret_cast<uint128_t*>(stsm_addrs[i] + tile_idx * (B_H * 64)));
        }
        cute::tma_store_fence();
        NamedBarrier::arrive_and_wait(128, WG_SELF_SYNC);
        if (s2g_pred) {
          const int g_tile_idx = WG_ID * 4 + tile_idx;
          SM90_TMA_STORE_2D::copy(
              &tma_params.tensor_map_O,
              plan.work.epilogue.o.data() + g_tile_idx * (B_H * 64),
              g_tile_idx * 64,
              s_q_idx * params.h_q + q_h_idx * B_H);
        }
      }
      cute::tma_store_arrive();
    }

    if constexpr (WG_ID == 1) {
      if (idx_in_warpgroup % 4 == 0) {
        CUTE_UNROLL
        for (int row = 0; row < 2; ++row) {
          const int real_row = get_AorC_row_idx(row, idx_in_warpgroup);
          const bool is_no_valid_tokens = (rL[row] == 0.0f);
          plan.work.epilogue.final_max_logits[real_row] = is_no_valid_tokens ? -INFINITY : rM[row] * CUDART_LN2_F;
          plan.work.epilogue.final_lse[real_row] =
              is_no_valid_tokens ? +INFINITY : logf(rL[row]) + rM[row] * CUDART_LN2_F;
        }
        asm volatile("" ::: "memory");
        cute::tma_store_fence();
      }
      NamedBarrier::arrive_and_wait(128, NamedBarriers::wg1_sync);
      if (idx_in_warpgroup == 0) {
        const int g_offset = s_q_idx * params.h_q + q_h_idx * B_H;
        SM90_BULK_COPY_S2G::copy(
            plan.work.epilogue.final_max_logits, params.max_logits + g_offset, B_H * sizeof(float));
        SM90_BULK_COPY_S2G::copy(plan.work.epilogue.final_lse, params.lse + g_offset, B_H * sizeof(float));
        cute::tma_store_arrive();
      }
    }
    cute::tma_store_wait<0>();
  }

  // ========================================================================
  // Main Device Entry
  // ========================================================================
  template <typename TMAParamType>
  static __device__ __forceinline__ void
  devfunc(const SparseMlaQ8Kv8PrefillParams& params, const TMAParamType& tma_params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int num_h_blocks = params.h_q / B_H;
    const int q_h_idx = blockIdx.x % num_h_blocks;
    const int raw_s_q_idx = blockIdx.x / num_h_blocks;
    // Launch longest query groups first to minimize tail-wave stragglers.
    const int s_q_idx = params.s_q - 1 - raw_s_q_idx;
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlanV3& plan = *reinterpret_cast<SharedMemoryPlanV3*>(wksp_buf);

    const float q_scale = __ldg(params.q_scale_ptr);
    const float kv_scale = __ldg(params.kv_scale_ptr);
    const float qk_combined_scale_div_log2 = q_scale * kv_scale * params.sm_scale_div_log2;

    if (warp_idx == 0 && elect_one_sync()) {
      cute::prefetch_tma_descriptor(&tma_params.tensor_map_O);
      CUTE_UNROLL
      for (int s = 0; s < 3; ++s) {
        plan.bar_k_ready_nope[s].init(128 + 64);  // 128 cp.async arrives + 64 generic kv_mask arrives
        if constexpr (D_QK == 576) {
          plan.bar_k_ready_rope[s].init(128);
        }
        plan.bar_k_free[s].init(256);  // 128 WG0 + 128 WG1
      }
      fence_barrier_init();
    }
    __syncthreads();

    const int raw_topk_length = __ldg(params.topk_length + s_q_idx);
    const int topk_length =
        raw_topk_length < 0 ? 0 : (raw_topk_length > params.topk ? params.topk : raw_topk_length);
    const int num_topk_blocks = ku::ceil_div(topk_length, (int)B_TOPK);

    if (warpgroup_idx == 0) {
      cutlass::arch::warpgroup_reg_alloc<232>();
      run_consumer<0>(
          params, tma_params, plan, s_q_idx, q_h_idx, idx_in_warpgroup, num_topk_blocks, kv_scale,
          qk_combined_scale_div_log2);
    } else if (warpgroup_idx == 1) {
      cutlass::arch::warpgroup_reg_alloc<232>();
      run_consumer<1>(
          params, tma_params, plan, s_q_idx, q_h_idx, idx_in_warpgroup, num_topk_blocks, kv_scale,
          qk_combined_scale_div_log2);
    } else {
      // ================================================================
      // Producer WG2: Pure Streaming DMA (ZERO V-transpose, ZERO wait_group, ZERO bar.sync)
      // ================================================================
      cutlass::arch::warpgroup_reg_dealloc<40>();

      const int w = idx_in_warpgroup >> 5;     // 0..3
      const int lane = idx_in_warpgroup & 31;  // 0..31

      const int* gIndices = params.indices + s_q_idx * int64_t(params.stride_indices_s_q);
      const uint8_t* gUbitsU8 = (params.ubits_u8 != nullptr)
                                    ? (params.ubits_u8 + s_q_idx * int64_t(params.stride_indices_s_q))
                                    : nullptr;
      const int* gUbitsI32 = (params.ubits_u8 == nullptr)
                                 ? (params.ubits + s_q_idx * int64_t(params.stride_indices_s_q))
                                 : nullptr;
      const fp8_t* gKV = reinterpret_cast<const fp8_t*>(params.kv);
      const int64_t kv_row_stride = params.stride_kv_s_kv;

      // NoPE SW128 geometry: 1 token per warp -> 32 lanes x 16B = 512B full row (4x 128B cache lines)
      const int tile_128 = lane >> 3;       // 0..3
      const int col_128 = (lane & 7) * 16;  // 0, 16, ..., 112
      const int g_col = lane * 16;          // 0, 16, ..., 496
      const fp8_t* gKV_nope_col = gKV + g_col;

      // RoPE SW64 geometry (D_QK == 576): 8 tokens per warp -> 4 lanes x 16B = 64B per token
      const int rope_row_in_8 = lane >> 2;   // 0..7
      const int rope_col = (lane & 3) * 16;  // 0, 16, 32, 48
      const int rope_sw_col = rope_col ^ (((rope_row_in_8 >> 1) & 3) << 4);
      const fp8_t* gKV_rope_col = gKV + 512 + rope_col;

      int m6 = 0;  // b % 6 -> s = m6 % 3, ph = (m6 >= 3)
      CUTE_NO_UNROLL
      for (int b = 0; b < num_topk_blocks; ++b) {
        const int s = (m6 >= 3) ? (m6 - 3) : m6;
        const uint32_t ph = (m6 >= 3) ? 1u : 0u;

        // First 3 blocks (b = 0, 1, 2) fill free ring slots immediately; b >= 3 waits for (b - 3) release.
        if (b >= 3) {
          plan.bar_k_free[s].wait(ph ^ 1u);
        }

        // 1. Coalesced index + ubits load (lanes 0..15 own rows w*16 .. w*16+15)
        int64_t row_kv_off_lane = 0;
        uint8_t row_mask_lane = 0u;
        if (lane < 16) {
          const int offs = b * B_TOPK + w * 16 + lane;
          int t = 0;
          uint8_t m = 0u;
          if (offs < topk_length) {
            t = __ldg(gIndices + offs);
            if (t >= 0 && t < params.s_kv) {
              m = (gUbitsU8 != nullptr) ? __ldg(gUbitsU8 + offs)
                                        : static_cast<uint8_t>(__ldg(gUbitsI32 + offs) & 0xff);
            } else {
              t = 0;
            }
          }
          row_kv_off_lane = static_cast<int64_t>(t) * kv_row_stride;
          row_mask_lane = m;
          plan.kv_mask[s][w * 16 + lane] = m;
          plan.bar_k_ready_nope[s].arrive();  // 64 generic-proxy arrives across 4 warps
        }

        // 2. 1-token-per-warp coalesced SW128 NoPE cp.async
        fp8_t* sK_nope_base = plan.work.mainloop.k[s].nope.data() + tile_128 * (B_TOPK * 128) + w * (16 * 128);
#pragma unroll 2
        for (int r = 0; r < 16; ++r) {
          const int64_t tok_off = __shfl_sync(0xffffffffu, row_kv_off_lane, r);
          const uint32_t m_u32 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(row_mask_lane), r);
          const int sw_col = col_128 ^ ((r & 7) << 4);
          cp_async_cg_l2_256B(
              gKV_nope_col + tok_off,
              sK_nope_base + r * 128 + sw_col,
              m_u32 != 0u);
        }
        cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&plan.bar_k_ready_nope[s]));

        // 3. D_QK == 576: SW64 RoPE cp.async (2 iterations of 8 tokens per warp)
        if constexpr (D_QK == 576) {
          fp8_t* sK_rope_base = plan.work.mainloop.k[s].rope.data() + w * (16 * 64);
          CUTE_UNROLL
          for (int g8 = 0; g8 < 2; ++g8) {
            const int r = g8 * 8 + rope_row_in_8;
            const int64_t tok_off = __shfl_sync(0xffffffffu, row_kv_off_lane, r);
            const uint32_t m_u32 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(row_mask_lane), r);
            cp_async_cg_l2_256B(
                gKV_rope_col + tok_off,
                sK_rope_base + r * 64 + rope_sw_col,
                m_u32 != 0u);
          }
          cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&plan.bar_k_ready_rope[s]));
        }

        m6 = (m6 == 5) ? 0 : (m6 + 1);
      }
    }
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
  }

  // ========================================================================
  // Host-Side Launch
  // ========================================================================
  static void run(const SparseMlaQ8Kv8PrefillParams& params, cudaStream_t stream) {
    CUtensorMap tensor_map_O;
    {
      const uint64_t total_out_rows =
          (params.real_num_tokens > 0)
              ? static_cast<uint64_t>(params.real_num_tokens) * 8ULL
              : static_cast<uint64_t>(params.s_q) * static_cast<uint64_t>(params.h_q);
      uint64_t size[2] = {(uint64_t)D_V, total_out_rows};
      uint64_t stride[1] = {D_V * sizeof(bf16)};
      uint32_t box_size[2] = {64, B_H};
      uint32_t elem_stride[2] = {1, 1};
      CUresult res = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
          &tensor_map_O,
          CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          2,
          params.out,
          size,
          stride,
          box_size,
          elem_stride,
          CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
          CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
          CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      CHECK_HOST(res == CUresult::CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with error " << res;
    }

    TmaParams_t tma_p = {tensor_map_O};

    auto kernel = &sparse_mla_q8kv8_prefill_v3_kernel<SparseMlaQ8Kv8PrefillKernelV3<D_QK>, TmaParams_t>;

    constexpr size_t smem_size = sizeof(SharedMemoryPlanV3);
    sglang::host::runtime::set_max_dynamic_smem(kernel, smem_size);

    const auto num_blocks = static_cast<uint32_t>((params.h_q / B_H) * params.s_q);
    sglang::host::LaunchKernel(num_blocks, NUM_THREADS, stream, smem_size)
        .config({.cluster_dim = dim3(1, 1, 1)})(kernel, params, tma_p);
  }
};

template <typename Kernel, typename TMAParamsT>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1) sparse_mla_q8kv8_prefill_v3_kernel(
    __grid_constant__ const SparseMlaQ8Kv8PrefillParams params, __grid_constant__ const TMAParamsT tma_params) {
  Kernel::devfunc(params, tma_params);
}

template <int D_QK>
void run_sparse_mla_q8kv8_prefill_v3_kernel(const SparseMlaQ8Kv8PrefillParams& params, cudaStream_t stream) {
  SparseMlaQ8Kv8PrefillKernelV3<D_QK>::run(params, stream);
}

}  // namespace fwd_v3
}  // namespace sm90
