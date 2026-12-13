// Fused BF16 LayerNorm + per-token group-128 FP8 E4M3 quantization (no BF16
// output write) with TMA-aligned column-major FP32 scales and optional zero-copy
// row padding (`M_out >= M`).
//
// Designed for H = 6144 on SM90 (H200): 384 threads (12 warps) per CTA, 1 CTA
// per output row, 16 contiguous BF16 elements/thread (2 x 16B loads, 1 x 16B
// coalesced FP8 store), 8 contiguous threads = 128 elements = 1 FP8 group
// (3-step intra-warp `warp::reduce_max<8>`, zero SMEM for quant).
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

struct LayerNormFp8GroupQuantParams {
  const void* __restrict__ input;    // [num_tokens, kDim], bf16
  const void* __restrict__ weight;   // [kDim], WeightT (fp32 or bf16)
  const void* __restrict__ bias;     // [kDim], WeightT or nullptr
  void* __restrict__ out_fp8;        // [num_out_rows, kDim], fp8_e4m3
  float* __restrict__ out_scale;     // [kDim / 128, scale_col_stride], fp32 col-major
  int64_t input_stride;              // elements
  int64_t out_fp8_stride;            // elements
  int64_t scale_col_stride;          // >= num_out_rows, multiple of 4
  uint32_t num_tokens;               // active rows M
  uint32_t num_out_rows;             // total output rows M_out >= M (gridDim.x)
  float eps;
};

template <int64_t kDim, typename WeightT, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(kDim / 16, 4) void layernorm_fp8_group_quant_kernel(
    const LayerNormFp8GroupQuantParams __grid_constant__ params) {
  using namespace device;
  static_assert(kDim % 128 == 0, "kDim must be a multiple of 128");
  static_assert(
      kDim >= 512 && kDim <= 16384 && (kDim / 16) % kWarpThreads == 0,
      "kDim / 16 must be whole warps and <= 1024 threads");
  static_assert(
      std::is_same_v<WeightT, fp32_t> || std::is_same_v<WeightT, bf16_t>,
      "WeightT must be fp32_t or bf16_t");

  constexpr uint32_t kNumThreads = static_cast<uint32_t>(kDim / 16);
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
  constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
  constexpr float kFp8Max = 448.0f;
  constexpr float kInvFp8Max = 1.0f / 448.0f;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const uint32_t group_idx = tid >> 3;
  const uint32_t row = blockIdx.x;

  const auto out_fp8_row = assume_global(
      pointer::offset<fp8_e4m3_t>(params.out_fp8, static_cast<int64_t>(row) * params.out_fp8_stride));

  // Padding rows [num_tokens .. num_out_rows): zero FP8 activations and set scales to 1.0f.
  if (row >= params.num_tokens) {
    AlignedVector<fp8x2_e4m3_t, 8> zero_q;
    zero_q.fill(fp8x2_e4m3_t{fp32x2_t{0.0f, 0.0f}});
    zero_q.store(out_fp8_row, tid);
    if ((tid & 7u) == 0u) {
      assume_global(params.out_scale)[static_cast<int64_t>(group_idx) * params.scale_col_stride + row] = 1.0f;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ float s_mean[kNumWarps];
  __shared__ float s_var[kNumWarps];

  PDLWaitPrimary<kUsePDL>();

  const auto input_row = assume_global(
      pointer::offset<bf16_t>(params.input, static_cast<int64_t>(row) * params.input_stride));

  // 16 contiguous bf16 elements/thread = 2 x 16B loads (8 bf16x2_t pairs).
  // 8 contiguous threads cover 128 contiguous elements = 1 FP8 group.
  AlignedVector<bf16x2_t, 4> x[2];
  x[0].load(input_row, static_cast<int64_t>(tid) * 2 + 0);
  x[1].load(input_row, static_cast<int64_t>(tid) * 2 + 1);

  // Pass 1: row mean in FP32.
  float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto vf = cast<fp32x2_t>(x[v][j]);
      sum0 += vf.x;
      sum1 += vf.y;
    }
  }
  const float warp_sum = warp::reduce_sum(sum0 + sum1);
  if (lane_id == 0) s_mean[warp_id] = warp_sum;
  __syncthreads();
  float total_sum = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kNumWarps; ++w) {
    total_sum += s_mean[w];
  }
  const float mean = total_sum * kInvDim;

  // Pass 2: row variance in FP32.
  float var0 = 0.0f, var1 = 0.0f;
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto vf = cast<fp32x2_t>(x[v][j]);
      const float dx = vf.x - mean;
      const float dy = vf.y - mean;
      var0 = fmaf(dx, dx, var0);
      var1 = fmaf(dy, dy, var1);
    }
  }
  const float warp_var = warp::reduce_sum(var0 + var1);
  if (lane_id == 0) s_var[warp_id] = warp_var;
  __syncthreads();
  float total_var = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kNumWarps; ++w) {
    total_var += s_var[w];
  }
  const float rstd = math::rsqrt(total_var * kInvDim + params.eps);

  // Pass 3: affine LayerNorm in FP32 -> round to bf16x2_t -> track local absmax.
  // Overwrites x in-place to keep peak register usage well within launch bounds.
  const auto weight_ptr = assume_global(params.weight);
  const auto bias_ptr = kHasBias ? assume_global(params.bias) : static_cast<const void*>(nullptr);
  bf16x2_t local_amax2 = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
    if constexpr (std::is_same_v<WeightT, fp32_t>) {
      AlignedVector<fp32_t, 4> w0, w1;
      w0.load(weight_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 0);
      w1.load(weight_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 1);
      AlignedVector<fp32_t, 4> b0, b1;
      if constexpr (kHasBias) {
        b0.load(bias_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 0);
        b1.load(bias_ptr, static_cast<int64_t>(tid) * 4 + v * 2 + 1);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto vf = cast<fp32x2_t>(x[v][j]);
        const float wx = (j < 2) ? w0[j * 2 + 0] : w1[(j - 2) * 2 + 0];
        const float wy = (j < 2) ? w0[j * 2 + 1] : w1[(j - 2) * 2 + 1];
        float nx = (vf.x - mean) * rstd;
        float ny = (vf.y - mean) * rstd;
        if constexpr (kHasBias) {
          const float bx = (j < 2) ? b0[j * 2 + 0] : b1[(j - 2) * 2 + 0];
          const float by = (j < 2) ? b0[j * 2 + 1] : b1[(j - 2) * 2 + 1];
          nx = fmaf(nx, wx, bx);
          ny = fmaf(ny, wy, by);
        } else {
          nx *= wx;
          ny *= wy;
        }
        const bf16x2_t y_pair = cast<bf16x2_t>(fp32x2_t{nx, ny});
        x[v][j] = y_pair;
        const bf16x2_t abs_pair = math::abs(y_pair);
        local_amax2 = (v == 0 && j == 0) ? abs_pair : math::max(local_amax2, abs_pair);
      }
    } else {
      AlignedVector<bf16x2_t, 4> wv;
      wv.load(weight_ptr, static_cast<int64_t>(tid) * 2 + v);
      AlignedVector<bf16x2_t, 4> bv;
      if constexpr (kHasBias) {
        bv.load(bias_ptr, static_cast<int64_t>(tid) * 2 + v);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto vf = cast<fp32x2_t>(x[v][j]);
        const auto wf = cast<fp32x2_t>(wv[j]);
        float nx = (vf.x - mean) * rstd;
        float ny = (vf.y - mean) * rstd;
        if constexpr (kHasBias) {
          const auto bf = cast<fp32x2_t>(bv[j]);
          nx = fmaf(nx, wf.x, bf.x);
          ny = fmaf(ny, wf.y, bf.y);
        } else {
          nx *= wf.x;
          ny *= wf.y;
        }
        const bf16x2_t y_pair = cast<bf16x2_t>(fp32x2_t{nx, ny});
        x[v][j] = y_pair;
        const bf16x2_t abs_pair = math::abs(y_pair);
        local_amax2 = (v == 0 && j == 0) ? abs_pair : math::max(local_amax2, abs_pair);
      }
    }
  }

  // Pass 4: 8-thread intra-warp group-128 absmax + FP8 E4M3 quant + 16B coalesced store.
  const auto amax2 = cast<fp32x2_t>(warp::reduce_max<8>(local_amax2));
  const float amax = fmaxf(fmaxf(amax2.x, amax2.y), 1e-10f);
  const float scale = amax * kInvFp8Max;
  const float inv_scale = kFp8Max / amax;
  const fp32x2_t inv_scale2{inv_scale, inv_scale};

  AlignedVector<fp8x2_e4m3_t, 8> q_out;
#pragma unroll
  for (uint32_t v = 0; v < 2; ++v) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto yf = cast<fp32x2_t>(x[v][j]);
      q_out[v * 4 + j] = fp8x2_e4m3_t{math::mul_f32x2(yf, inv_scale2)};
    }
  }
  q_out.store(out_fp8_row, tid);
  if ((tid & 7u) == 0u) {
    assume_global(params.out_scale)[static_cast<int64_t>(group_idx) * params.scale_col_stride + row] = scale;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kDim, typename WeightT, bool kHasBias, bool kUsePDL>
struct LayerNormFp8GroupQuantKernel {
#ifdef USE_ROCM
  static_assert(kDim == 0, "LayerNormFp8GroupQuantKernel is CUDA-only");
#endif
  static constexpr uint32_t kNumThreads = static_cast<uint32_t>(kDim / 16);
  static constexpr auto kernel = layernorm_fp8_group_quant_kernel<kDim, WeightT, kHasBias, kUsePDL>;

  static void run(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> bias,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView out_scale_col,
      const float eps) {
    using namespace host;
    constexpr int64_t D = kDim;
    constexpr int64_t kNumGroups = D / 128;
    auto M = SymbolicSize{"num_tokens"};
    auto M_out = SymbolicSize{"num_out_rows"};
    auto S_col = SymbolicSize{"scale_col_stride"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();

    TensorMatcher({M, D})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(input);
    TensorMatcher({D})
        .with_dtype<WeightT>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(weight);
    if constexpr (kHasBias) {
      CHECK_HOST(bias.has_value()) << "bias tensor required when kHasBias=true";
      TensorMatcher({D})
          .with_dtype<WeightT>()
          .with_device(device_sym)
          .ensure_alignment(16)
          .verify(bias.value());
    }
    TensorMatcher({M_out, D})
        .with_strides({-1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(out_fp8);
    TensorMatcher({kNumGroups, S_col})
        .with_dtype<fp32_t>()
        .with_device(device_sym)
        .ensure_alignment(16)
        .verify(out_scale_col);

    const int64_t num_tokens = M.unwrap();
    const int64_t num_out_rows = M_out.unwrap();
    const int64_t scale_col_stride = S_col.unwrap();
    CHECK_HOST(num_out_rows >= num_tokens)
        << "out_fp8 rows (" << num_out_rows << ") must be >= input rows (" << num_tokens << ")";
    CHECK_HOST(scale_col_stride >= num_out_rows && scale_col_stride % 4 == 0)
        << "scale_col_stride (" << scale_col_stride << ") must be >= " << num_out_rows << " and a multiple of 4";
    if (num_out_rows == 0) return;

    LayerNormFp8GroupQuantParams params{};
    params.input = input.data_ptr();
    params.weight = weight.data_ptr();
    params.bias = kHasBias ? bias.value().data_ptr() : nullptr;
    params.out_fp8 = out_fp8.data_ptr();
    params.out_scale = static_cast<float*>(out_scale_col.data_ptr());
    params.input_stride = input.stride(0);
    params.out_fp8_stride = out_fp8.stride(0);
    params.scale_col_stride = scale_col_stride;
    params.num_tokens = static_cast<uint32_t>(num_tokens);
    params.num_out_rows = static_cast<uint32_t>(num_out_rows);
    params.eps = eps;

    LaunchKernel(static_cast<uint32_t>(num_out_rows), kNumThreads, device_sym.unwrap())
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
