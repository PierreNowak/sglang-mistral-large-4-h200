#pragma once

#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/push/epilogue/common.cuh>

namespace sglang::device::distributed::push {

using tvm::ffi::TensorView;

/// `residual_out = bf16(x + residual)`, `out = rmsnorm(residual_out)`; with
/// `kQuant = true`, also writes group-128 FP8 E4M3 `quantized` and TMA-aligned
/// col-major FP32 `scales` (`[kHiddenSize / 128, scale_col_stride]`).
template <uint32_t kHiddenSize, bool kQuant = false>
struct ResidualRMSNorm {
 public:
  static_assert(!kQuant || kHiddenSize % 128 == 0, "group-128 fp8 quant requires kHiddenSize % 128 == 0");
  using Vec = VecStorage<bf16_t>;
  template <uint32_t kClusterSize, uint32_t kNumWarps>
  using Smem = ClusterRowSum<kClusterSize, kNumWarps, 1>;

  struct Params {
    bf16_t* out;                // [num_tokens, kHiddenSize]
    const bf16_t* residual;     // [num_tokens, kHiddenSize]
    bf16_t* residual_out;       // [num_tokens, kHiddenSize], may alias `residual`
    const bf16_t* norm_weight;  // [kHiddenSize]
    float eps;
    fp8_e4m3_t* quantized;      // [num_tokens, kHiddenSize] (kQuant)
    float* scales;              // [kHiddenSize / 128, scale_col_stride] (kQuant)
    uint32_t scale_col_stride;  // >= num_tokens, multiple of 4 (kQuant)
  };

  SGL_DEVICE ResidualRMSNorm(const Params& p, uint32_t row, uint32_t col, uint32_t vid)
      : m_params(p), m_row(row), m_col(col), m_vid(vid) {
    m_residual.load(assume_global(p.residual), m_vid);
    m_norm_weight.load(assume_global(p.norm_weight), col);
  }

  template <typename SmemT>
  SGL_DEVICE void store(const Vec& x, SmemT& smem) const {
    smem.wait_peers();
    Vec sum;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      sum[j] = __hadd2(x[j], m_residual[j]);
    }
    sum.store(assume_global(m_params.residual_out), m_vid);
    const auto normed = smem.rms_norm(sum, m_norm_weight, m_params.eps, 1.0f / kHiddenSize);
    normed.store(assume_global(m_params.out), m_vid);
    if constexpr (kQuant) {
      quantize_group128(normed);
    }
  }

  static Params make_params(
      CallShape& shape,  //
      TensorView out,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps) requires (!kQuant) {
    shape.verify_tensor(out, kHiddenSize);
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    return {
        .out = get_pointer<bf16_t>(out),
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .eps = eps,
        .quantized = nullptr,
        .scales = nullptr,
        .scale_col_stride = 0,
    };
  }

  static Params make_params(
      CallShape& shape,  //
      TensorView out,
      TensorView residual,
      TensorView residual_out,
      TensorView norm_weight,
      float eps,
      TensorView quantized,
      TensorView scales) requires (kQuant) {
    using host::SymbolicSize;
    using host::TensorMatcher;
    shape.verify_tensor(out, kHiddenSize);
    shape.verify_tensor(residual, kHiddenSize);
    shape.verify_tensor(residual_out, kHiddenSize);
    shape.verify_weight(norm_weight, kHiddenSize);
    TensorMatcher({shape.m_tokens, kHiddenSize})
        .with_dtype<fp8_e4m3_t>()
        .with_device(shape.m_device)
        .ensure_alignment(8)
        .verify(quantized);
    auto aligned_m = SymbolicSize{"aligned_m"};
    TensorMatcher({kHiddenSize / 128, aligned_m})
        .with_dtype<fp32_t>()
        .with_device(shape.m_device)
        .ensure_alignment(16)
        .verify(scales);
    const auto num_tokens = shape.get_num_tokens();
    const auto scale_col_stride = aligned_m.unwrap();
    CHECK_HOST(scale_col_stride >= num_tokens && scale_col_stride % 4 == 0)
        << "scales col stride " << scale_col_stride << " must be >= " << num_tokens << " and 4-aligned";
    return {
        .out = get_pointer<bf16_t>(out),
        .residual = get_pointer<const bf16_t>(residual),
        .residual_out = get_pointer<bf16_t>(residual_out),
        .norm_weight = get_pointer<const bf16_t>(norm_weight),
        .eps = eps,
        .quantized = get_pointer<fp8_e4m3_t>(quantized),
        .scales = get_pointer<float>(scales),
        .scale_col_stride = static_cast<uint32_t>(scale_col_stride),
    };
  }

 private:
  /// Half-warp (16 threads x 8 bf16 = 128 elems) group-128 FP8 E4M3 quantization
  /// with DeepGEMM TMA-aligned column-major FP32 scales.
  SGL_DEVICE void quantize_group128(const Vec& normed) const {
    bf16x2_t local_amax2 = math::abs(normed[0]);
#pragma unroll
    for (uint32_t j = 1; j < kVecPairs<bf16_t>; ++j) {
      local_amax2 = math::max(local_amax2, math::abs(normed[j]));
    }
    const auto amax2 = cast<fp32x2_t>(warp::reduce_max<16>(local_amax2));
    const float amax = fmaxf(fmaxf(amax2.x, amax2.y), 1e-10f);
    const float scale = amax * (1.0f / 448.0f);
    const float inv_scale = 448.0f / amax;
    const fp32x2_t inv_scale2{inv_scale, inv_scale};
    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      const auto vf = cast<fp32x2_t>(normed[j]);
      q[j] = fp8x2_e4m3_t{math::mul_f32x2(vf, inv_scale2)};
    }
    q.store(assume_global(m_params.quantized), m_vid);
    if ((m_col & 15u) == 0u) {
      const uint32_t g = m_col >> 4;
      assume_global(m_params.scales)[static_cast<int64_t>(g) * m_params.scale_col_stride + m_row] = scale;
    }
  }

  const Params& m_params;
  uint32_t m_row;
  uint32_t m_col;
  uint32_t m_vid;
  Vec m_residual;
  Vec m_norm_weight;
};

// MiniMax M3 / Mistral Large 4
static_assert(Epilogue<ResidualRMSNorm<6144>>);
static_assert(Epilogue<ResidualRMSNorm<6144, true>>);

}  // namespace sglang::device::distributed::push
