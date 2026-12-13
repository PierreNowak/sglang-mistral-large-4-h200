// Fused BF16 (optional AddResidual) + RMSNorm + optional BF16 output + per-token
// group-128 FP8 E4M3 quantization with DeepGEMM TMA-aligned column-major FP32 scales.
//
// Designed for H = 6144 on SM90 (H200): 384 threads (12 warps) per CTA,
// 16 contiguous BF16 elements/thread (2 x 16B loads/stores, 1 x 16B coalesced
// FP8 store), 8 contiguous threads = 128 elements = 1 FP8 group (3-step
// intra-warp `warp::reduce_max<8>`, zero SMEM for quant).
//
// For M >= 256, each CTA processes 4 consecutive rows and coalesces the 4 FP32
// column-major scales per group into a single 16B `float4` store (eliminating
// 4B strided HBM sector write amplification), with a predicated scalar tail for
// M % 4 != 0 so padding columns are never overwritten out-of-bounds.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

struct AddRmsNormFp8GroupQuantParams {
  const void* __restrict__ input;     // [num_tokens, kDim], bf16
  void* __restrict__ residual;        // [num_tokens, kDim], bf16 (in-place, kAddResidual)
  const void* __restrict__ weight;    // [kDim], WeightT (bf16 or fp32)
  void* __restrict__ out_bf16;        // [num_tokens, kDim], bf16 (kWriteBf16)
  void* __restrict__ out_fp8;         // [num_tokens, kDim], fp8_e4m3
  float* __restrict__ out_scale;      // [kDim / 128, scale_col_stride], fp32 col-major
  int64_t input_stride;               // elements
  int64_t residual_stride;            // elements
  int64_t out_bf16_stride;            // elements
  int64_t out_fp8_stride;             // elements
  int64_t scale_col_stride;           // >= num_tokens, multiple of 4
  uint32_t num_tokens;                // active rows M
  float eps;
  float scale_eps;
};

template <int64_t kDim, typename WeightT, bool kAddResidual, bool kWriteBf16>
SGL_DEVICE float add_rmsnorm_fp8_process_row(
    const AddRmsNormFp8GroupQuantParams& params,
    const uint32_t row,
    float* s_sq,
    const uint32_t tid,
    const uint32_t warp_id,
    const uint32_t lane_id) {
  using namespace device;
  constexpr uint32_t kNumThreads = static_cast<uint32_t>(kDim / 16);
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
  constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
  constexpr float kFp8Max = 448.0f;
  constexpr float kInvFp8Max = 1.0f / 448.0f;

  const auto input_row = assume_global(
      pointer::offset<bf16_t>(params.input, static_cast<int64_t>(row) * params.input_stride));

  // 16 contiguous bf16 elements/thread = 2 x 16B loads (8 bf16x2_t pairs).
  // 8 contiguous threads cover 128 contiguous elements = 1 FP8 group.
  AlignedVector<bf16x2_t, 4> x[2];
  x[0].load(input_row, static_cast<int64_t>(tid) * 2 + 0);
  x[1].load(input_row, static_cast<int64_t>(tid) * 2 + 1);

  if constexpr (kAddResidual) {
    const auto residual_row = assume_global(
        pointer::offset<bf16_t>(params.residual, static_cast<int64_t>(row) * params.residual_stride));
    AlignedVector<bf16x2_t, 4> r[2];
    r[0].load(residual_row, static_cast<int64_t>(tid) * 2 + 0);
    r[1].load(residual_row, static_cast<int64_t>(tid) * 2 + 1);

#pragma unroll
    for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto xf = cast<fp32x2_t>(x[v][j]);
        const auto rf = cast<fp32x2_t>(r[v][j]);
        x[v][j] = cast<bf16x2_t>(fp32x2_t{xf.x + rf.x, xf.y + rf.y});
      }
    }
    x[0].store(residual_row, static_cast<int64_t>(tid) * 2 + 0);
    x[1].store(residual_row, static_cast<int64_t>(tid) * 2 + 1);
  }

  // Pass 1: row sum-of-squares in FP32 from BF16-rounded hidden state.
  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto sf = cast<fp32x2_t>(x[v][j]);
      sq0 = fmaf(sf.x, sf.x, sq0);
      sq1 = fmaf(sf.y, sf.y, sq1);
    }
  }
  const float warp_sq = warp::reduce_sum(sq0 + sq1);
  if (lane_id == 0) s_sq[warp_id] = warp_sq;
  __syncthreads();
  float total_sq = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kNumWarps; ++w) {
    total_sq += s_sq[w];
  }
  const float rstd = math::rsqrt(total_sq * kInvDim + params.eps);

  // Pass 2: RMSNorm in FP32 -> round to bf16x2_t -> optional BF16 store -> local absmax.
  const auto weight_ptr = assume_global(params.weight);
  void* out_bf16_row = nullptr;
  if constexpr (kWriteBf16) {
    out_bf16_row = assume_global(
        pointer::offset<bf16_t>(params.out_bf16, static_cast<int64_t>(row) * params.out_bf16_stride));
  }
  bf16x2_t local_amax2 = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
    if constexpr (std::is_same_v<WeightT, fp32_t>) {
      AlignedVector<fp32_t, 4> w0, w1;
      w0.load(weight_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 0);
      w1.load(weight_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 1);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto sf = cast<fp32x2_t>(x[v][j]);
        const float wx = (j < 2) ? w0[j * 2 + 0] : w1[(j - 2) * 2 + 0];
        const float wy = (j < 2) ? w0[j * 2 + 1] : w1[(j - 2) * 2 + 1];
        const bf16x2_t y_pair = cast<bf16x2_t>(fp32x2_t{(sf.x * rstd) * wx, (sf.y * rstd) * wy});
        x[v][j] = y_pair;
        const bf16x2_t abs_pair = math::abs(y_pair);
        local_amax2 = (v == 0 && j == 0) ? abs_pair : math::max(local_amax2, abs_pair);
      }
    } else {
      AlignedVector<bf16x2_t, 4> wv;
      wv.load(weight_ptr, static_cast<int64_t>(tid) * 2 + v);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto sf = cast<fp32x2_t>(x[v][j]);
        const auto wf = cast<fp32x2_t>(wv[j]);
        const bf16x2_t y_pair = cast<bf16x2_t>(fp32x2_t{(sf.x * rstd) * wf.x, (sf.y * rstd) * wf.y});
        x[v][j] = y_pair;
        const bf16x2_t abs_pair = math::abs(y_pair);
        local_amax2 = (v == 0 && j == 0) ? abs_pair : math::max(local_amax2, abs_pair);
      }
    }
    if constexpr (kWriteBf16) {
      x[v].store(out_bf16_row, static_cast<int64_t>(tid) * 2 + v);
    }
  }

  // Pass 3: 8-thread intra-warp group-128 absmax + FP8 E4M3 quant + 16B coalesced store.
  const auto amax2 = cast<fp32x2_t>(warp::reduce_max<8>(local_amax2));
  const float amax = fmaxf(fmaxf(amax2.x, amax2.y), params.scale_eps);
  const float scale = amax * kInvFp8Max;
  const float inv_scale = kFp8Max / amax;
  const fp32x2_t inv_scale2{inv_scale, inv_scale};

  AlignedVector<fp8x2_e4m3_t, 8> q_out;
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto yf = cast<fp32x2_t>(x[v][j]);
      const auto qf = math::mul_f32x2(yf, inv_scale2);
      q_out[v * 4 + j] = fp8x2_e4m3_t{fp32x2_t{fmaxf(qf.x, -kFp8Max), fmaxf(qf.y, -kFp8Max)}};
    }
  }
  const auto out_fp8_row = assume_global(
      pointer::offset<fp8_e4m3_t>(params.out_fp8, static_cast<int64_t>(row) * params.out_fp8_stride));
  q_out.store(out_fp8_row, tid);
  return scale;
}

template <int64_t kDim, typename WeightT, bool kAddResidual, bool kWriteBf16, bool kUsePDL, uint32_t kRowsPerCTA>
__global__ __launch_bounds__(kDim / 16, (kRowsPerCTA == 4 || (kDim / 16) > 512) ? 2 : 4) void add_rmsnorm_fp8_group_quant_kernel(
    const AddRmsNormFp8GroupQuantParams __grid_constant__ params) {
  using namespace device;
  static_assert(kDim % 128 == 0, "kDim must be a multiple of 128");
  static_assert(
      kDim >= 512 && kDim <= 16384 && (kDim / 16) % kWarpThreads == 0,
      "kDim / 16 must be whole warps and <= 1024 threads");
  static_assert(
      std::is_same_v<WeightT, fp32_t> || std::is_same_v<WeightT, bf16_t>,
      "WeightT must be fp32_t or bf16_t");
  static_assert(kRowsPerCTA == 1 || kRowsPerCTA == 4, "kRowsPerCTA must be 1 or 4");

  constexpr uint32_t kNumThreads = static_cast<uint32_t>(kDim / 16);
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const uint32_t group_idx = tid >> 3;

  PDLWaitPrimary<kUsePDL>();

  if constexpr (kRowsPerCTA == 1) {
    __shared__ float s_sq[kNumWarps];
    const uint32_t row = blockIdx.x;
    const float scale =
        add_rmsnorm_fp8_process_row<kDim, WeightT, kAddResidual, kWriteBf16>(params, row, s_sq, tid, warp_id, lane_id);
    if ((tid & 7u) == 0u) {
      assume_global(params.out_scale)[static_cast<int64_t>(group_idx) * params.scale_col_stride + row] = scale;
    }
  } else {
    // Dedicated SMEM slot per row in the 4-row tile (192B total for H=6144): zero reuse, zero race.
    __shared__ float s_sq[4][kNumWarps];
    const uint32_t row0 = blockIdx.x * 4u;
    if (row0 + 4u <= params.num_tokens) {
      float scales[4];
#pragma unroll
      for (uint32_t r = 0; r < 4u; ++r) {
        scales[r] = add_rmsnorm_fp8_process_row<kDim, WeightT, kAddResidual, kWriteBf16>(
            params, row0 + r, s_sq[r], tid, warp_id, lane_id);
      }
      if ((tid & 7u) == 0u) {
        // out_scale is 16B aligned, scale_col_stride % 4 == 0, and row0 % 4 == 0.
        auto* dst = assume_global(params.out_scale) + static_cast<int64_t>(group_idx) * params.scale_col_stride + row0;
        *reinterpret_cast<float4*>(dst) = make_float4(scales[0], scales[1], scales[2], scales[3]);
      }
    } else if (row0 < params.num_tokens) {
      const uint32_t valid_rows = params.num_tokens - row0;
      for (uint32_t r = 0; r < valid_rows; ++r) {
        const float scale = add_rmsnorm_fp8_process_row<kDim, WeightT, kAddResidual, kWriteBf16>(
            params, row0 + r, s_sq[r], tid, warp_id, lane_id);
        if ((tid & 7u) == 0u) {
          assume_global(params.out_scale)[static_cast<int64_t>(group_idx) * params.scale_col_stride + row0 + r] = scale;
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kDim, typename WeightT, bool kAddResidual, bool kWriteBf16, bool kUsePDL>
struct AddRmsNormFp8GroupQuantKernel {
#ifdef USE_ROCM
  static_assert(kDim == 0, "AddRmsNormFp8GroupQuantKernel is CUDA-only");
#endif
  static constexpr uint32_t kNumThreads = static_cast<uint32_t>(kDim / 16);
  static constexpr auto kernel_1row =
      add_rmsnorm_fp8_group_quant_kernel<kDim, WeightT, kAddResidual, kWriteBf16, kUsePDL, 1>;
  static constexpr auto kernel_4row =
      add_rmsnorm_fp8_group_quant_kernel<kDim, WeightT, kAddResidual, kWriteBf16, kUsePDL, 4>;

  static void run(
      const tvm::ffi::TensorView input,
      const tvm::ffi::Optional<tvm::ffi::TensorView> residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_bf16,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView out_scale_col,
      const float eps,
      const float scale_eps) {
    using namespace host;
    constexpr int64_t D = kDim;
    constexpr int64_t kNumGroups = D / 128;
    auto M = SymbolicSize{"num_tokens"};
    auto S_col = SymbolicSize{"scale_col_stride"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();

    TensorMatcher({M, D})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(input);
    CHECK_HOST(input.stride(0) % 8 == 0) << "input stride(0) must be a multiple of 8";

    if constexpr (kAddResidual) {
      CHECK_HOST(residual.has_value()) << "residual tensor required when kAddResidual=true";
      TensorMatcher({M, D})
          .with_strides({-1, 1})
          .with_dtype<bf16_t>()
          .with_device(device_sym)
          .ensure_alignment(16)
          .verify(residual.value());
      CHECK_HOST(residual.value().stride(0) % 8 == 0) << "residual stride(0) must be a multiple of 8";
    }

    TensorMatcher({D})
        .with_dtype<WeightT>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(weight);

    if constexpr (kWriteBf16) {
      CHECK_HOST(out_bf16.has_value()) << "out_bf16 tensor required when kWriteBf16=true";
      TensorMatcher({M, D})
          .with_strides({-1, 1})
          .with_dtype<bf16_t>()
          .with_device(device_sym)
          .ensure_alignment(16)
          .verify(out_bf16.value());
      CHECK_HOST(out_bf16.value().stride(0) % 8 == 0) << "out_bf16 stride(0) must be a multiple of 8";
    }

    TensorMatcher({M, D})
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(out_fp8);
    CHECK_HOST(out_fp8.stride(0) % 16 == 0) << "out_fp8 stride(0) must be a multiple of 16";

    TensorMatcher({kNumGroups, S_col})
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(out_scale_col);

    const int64_t num_tokens = M.unwrap();
    const int64_t scale_col_stride = S_col.unwrap();
    CHECK_HOST(scale_col_stride >= num_tokens && scale_col_stride % 4 == 0)
        << "scale_col_stride (" << scale_col_stride << ") must be >= " << num_tokens << " and a multiple of 4";
    if (num_tokens == 0) return;

    AddRmsNormFp8GroupQuantParams params{};
    params.input = input.data_ptr();
    params.residual = kAddResidual ? residual.value().data_ptr() : nullptr;
    params.weight = weight.data_ptr();
    params.out_bf16 = kWriteBf16 ? out_bf16.value().data_ptr() : nullptr;
    params.out_fp8 = out_fp8.data_ptr();
    params.out_scale = static_cast<float*>(out_scale_col.data_ptr());
    params.input_stride = input.stride(0);
    params.residual_stride = kAddResidual ? residual.value().stride(0) : 0;
    params.out_bf16_stride = kWriteBf16 ? out_bf16.value().stride(0) : 0;
    params.out_fp8_stride = out_fp8.stride(0);
    params.scale_col_stride = scale_col_stride;
    params.num_tokens = static_cast<uint32_t>(num_tokens);
    params.eps = eps;
    params.scale_eps = scale_eps;

    if (num_tokens >= 256) {
      const uint32_t num_blocks = static_cast<uint32_t>((num_tokens + 3) / 4);
      LaunchKernel(num_blocks, kNumThreads, device_sym.unwrap()).enable_pdl(kUsePDL)(kernel_4row, params);
    } else {
      LaunchKernel(static_cast<uint32_t>(num_tokens), kNumThreads, device_sym.unwrap())
          .enable_pdl(kUsePDL)(kernel_1row, params);
    }
  }
};

}  // namespace sglang
