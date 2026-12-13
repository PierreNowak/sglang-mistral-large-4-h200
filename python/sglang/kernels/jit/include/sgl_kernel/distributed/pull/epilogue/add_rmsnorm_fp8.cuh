#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/distributed/pull/epilogue/common.cuh>

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang::device::distributed::pull {

using tvm::ffi::Optional, tvm::ffi::TensorView;

enum class AddRMSNormMode : uint32_t {
  kBf16Out = 0,
  kFp8Only = 1,
  kCaptureResidual = 2,
};

/**
 * \brief Residual add + optional RMSNorm + optional group-128 FP8 quant on this rank's
 *        rows of a row-sharded residual stream (Mistral Large 4 prefill pull fusion):
 *
 *        1. `v = bf16(x + residual)` (single-rounded BF16 add via `__hadd2`), stored locally
 *           back into this rank's `[rows, hidden]` residual shard.
 *        2. Mode-dependent multicast output to all ranks:
 *           - `kCaptureResidual`: multicasts `v` (BF16) so every rank captures the full
 *             unnormalized post-add residual (e.g. DSpark `aux_hidden_states`) with zero
 *             extra NVLink bytes, followed by local RMSNorm+FP8 quant.
 *           - `kBf16Out`: computes `y = bf16(v * norm_weight * rsqrt(mean(v^2) + eps))`
 *             and multicasts `y` (BF16) for boundaries with BF16 consumers (`kv_a_proj`,
 *             `indexer`, MoE `gate`/experts).
 *           - `kFp8Only`: computes `y` in registers, quantizes per 128 values with
 *             `scale = max(amax, 1e-10) / 448`, `inv_scale = 448 / max(amax, 1e-10)`,
 *             and multicasts ONLY `(y_fp8, scales)` (49.5 MiB vs 96 MiB BF16 at M=8192).
 */
template <uint32_t kHiddenSize, AddRMSNormMode kMode>
struct AddRMSNormFp8 {
 public:
  using Tile = RowTile<kHiddenSize>;
  using Vec = VecStorage<bf16_t>;
  // GroupRowSum requires kNumSums >= 1 (zero-length arrays are ill-formed in C++);
  // kCaptureResidual simply never calls smem.publish / smem.total.
  static constexpr uint32_t kNumSums = 1;
  static constexpr uint32_t kGroupVecs = 128 / 8;  // 16 consecutive threads = 128 elems
  static constexpr float kFp8Max = 448.0f;
  static constexpr float kInvFp8Max = 1.0f / 448.0f;
  static_assert(Tile::kRowVecs % 2 == 0, "kRowVecs must be even for 16B paired FP8 stores");
  static_assert(Tile::kRowVecs % kGroupVecs == 0, "kHiddenSize must be a multiple of 128");

  struct Params {
    bf16_t* residual;           // [shard rows, hidden], this rank's rows, updated in place
    const bf16_t* norm_weight;  // [hidden] (kBf16Out / kFp8Only)
    float eps;                  // (kBf16Out / kFp8Only)
    uint8_t* out_mc;            // [num_tokens, hidden]: fp8 (kFp8Only) or bf16, multicast VA
    float* scales_mc;           // [num_tokens, hidden / 128] fp32, multicast VA (kFp8Only)
    int64_t scale_row;          // scales stride between rows, in floats
    int64_t scale_group;        // scales stride between groups, in floats
  };

  template <uint32_t kNumRows>
  struct Inputs {
    Vec residual[kNumRows];
  };

  SGL_DEVICE explicit AddRMSNormFp8(const Params& p) : m_params(p) {
    if constexpr (kMode != AddRMSNormMode::kCaptureResidual) {
      m_norm_weight.load(assume_global(p.norm_weight), threadIdx.x);
    }
  }

  template <uint32_t kNumRows>
  SGL_DEVICE Inputs<kNumRows> prefetch(RowGroup group) const {
    Inputs<kNumRows> in;
#pragma unroll
    for (uint32_t u = 0; u < kNumRows; ++u) {
      in.residual[u].load(assume_global(m_params.residual), group.template local_vec<Tile::kRowVecs>(u));
    }
    return in;
  }

  template <uint32_t kNumRows, typename Smem>
  SGL_DEVICE void
  store(RowGroup group, const Vec (&x)[kNumRows], const Inputs<kNumRows>& in, Smem& smem, uint32_t phase) const {
    Vec stream[kNumRows];
#pragma unroll
    for (uint32_t u = 0; u < kNumRows; ++u) {
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        stream[u][j] = __hadd2(x[u][j], in.residual[u][j]);
      }
      stream[u].store(assume_global(m_params.residual), group.template local_vec<Tile::kRowVecs>(u));
      if constexpr (kMode == AddRMSNormMode::kCaptureResidual) {
        ptx::st_multimem_16B(stream[u], m_params.out_mc, group.template vec<Tile::kRowVecs>(u));
      }
    }

    if constexpr (kMode != AddRMSNormMode::kCaptureResidual) {
      float sum[kNumRows];
#pragma unroll
      for (uint32_t u = 0; u < kNumRows; ++u) {
        sum[u] = square_sum(stream[u]);
      }
      smem.template publish<kNumRows>(sum, phase, 0);
#pragma unroll
      for (uint32_t u = 0; u < kNumRows; ++u) {
        const auto r = rms_factor(smem.total(u, phase, 0), 1.0f / kHiddenSize, m_params.eps);
        const auto y = bf16_norm_scale(stream[u], m_norm_weight, r);
        if constexpr (kMode == AddRMSNormMode::kBf16Out) {
          ptx::st_multimem_16B(y, m_params.out_mc, group.template vec<Tile::kRowVecs>(u));
        } else {
          quantize_and_store(y, group, u);
        }
      }
    }
  }

  static Params make_params(
      CallShape& shape,
      TensorView residual,
      int64_t rows,
      Optional<TensorView> norm_weight,
      float eps,
      TensorView out,
      int64_t out_mc,
      Optional<TensorView> scales,
      int64_t scales_mc) {
    using host::TensorMatcher;
    constexpr bool kNeedsNorm = (kMode != AddRMSNormMode::kCaptureResidual);
    constexpr bool kNeedsScales = (kMode == AddRMSNormMode::kFp8Only);

    CHECK_HOST(norm_weight.has_value() == kNeedsNorm)
        << "norm_weight presence mismatch for AddRMSNormMode";
    CHECK_HOST(scales.has_value() == kNeedsScales)
        << "scales presence mismatch for AddRMSNormMode";

    TensorMatcher({-1, kHiddenSize})
        .with_dtype<bf16_t>()
        .with_device(shape.m_device)
        .ensure_alignment(16)
        .verify(residual);
    CHECK_HOST(residual.size(0) == rows)
        << "residual holds " << residual.size(0) << " rows, the shard " << rows;
    if constexpr (kNeedsNorm) {
      shape.verify_weight(*norm_weight, kHiddenSize);
    }
    CHECK_HOST(out_mc != 0) << "the output needs a multicast address";

    Params p{
        .residual = get_pointer<bf16_t>(residual),
        .norm_weight = kNeedsNorm ? get_pointer<const bf16_t>(*norm_weight) : nullptr,
        .eps = eps,
        .out_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(out_mc)),
        .scales_mc = nullptr,
        .scale_row = 0,
        .scale_group = 0,
    };

    if constexpr (kMode == AddRMSNormMode::kFp8Only) {
      TensorMatcher({shape.m_tokens, kHiddenSize})
          .with_dtype<fp8_e4m3_t>()
          .with_device(shape.m_device)
          .ensure_alignment(16)
          .verify(out);
      TensorMatcher({shape.m_tokens, kHiddenSize / 128})
          .with_strides({-1, -1})
          .with_dtype<fp32_t>()
          .with_device(shape.m_device)
          .verify(*scales);
      CHECK_HOST(scales_mc != 0) << "the scales need a multicast address";
      CHECK_HOST((static_cast<uintptr_t>(scales_mc) & 3u) == 0u)
          << "scales_mc must be 4-byte aligned";
      p.scales_mc = reinterpret_cast<float*>(static_cast<uintptr_t>(scales_mc));
      p.scale_row = (*scales).stride(0);
      p.scale_group = (*scales).stride(1);
    } else {
      shape.verify_tensor(out, kHiddenSize);
    }
    return p;
  }

 private:
  SGL_DEVICE static float square_sum(const Vec& x) {
    float acc0 = 0.0f, acc1 = 0.0f;
    bf16_square_sum(x, acc0, acc1);
    return acc0 + acc1;
  }

  SGL_DEVICE void quantize_and_store(const Vec& y, RowGroup group, uint32_t u) const {
    const uint32_t col = threadIdx.x;
    fp32x2_t f[kVecPairs<bf16_t>];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      f[j] = cast<fp32x2_t>(y[j]);
      amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    amax = warp::reduce_max<kGroupVecs>(amax);
    const float amax_clamped = fmaxf(amax, 1e-10f);
    const float scale = amax_clamped * kInvFp8Max;
    const float inv_scale = kFp8Max / amax_clamped;
    const fp32x2_t inv_scale2{inv_scale, inv_scale};

    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      q[j] = to_fp8_e4m3(math::mul_f32x2(f[j], inv_scale2));
    }
    const auto words = *reinterpret_cast<const uint2*>(&q);
    const uint32_t peer_x = __shfl_xor_sync(0xffffffffu, words.x, 1);
    const uint32_t peer_y = __shfl_xor_sync(0xffffffffu, words.y, 1);
    if ((col & 1u) == 0u) {
      const uint4 pair = make_uint4(words.x, words.y, peer_x, peer_y);
      ptx::st_multimem_16B(pair, m_params.out_mc, group.template vec<Tile::kRowVecs>(u) / 2);
    }
    if ((col & (kGroupVecs - 1u)) == 0u) {
      const auto row = int64_t{group.row} + u;
      const auto dst = m_params.scales_mc + row * m_params.scale_row + (col / kGroupVecs) * m_params.scale_group;
      ptx::multimem_store_relaxed(reinterpret_cast<uint32_t*>(dst), __float_as_uint(scale));
    }
  }

  const Params& m_params;
  Vec m_norm_weight;
};

}  // namespace sglang::device::distributed::pull
