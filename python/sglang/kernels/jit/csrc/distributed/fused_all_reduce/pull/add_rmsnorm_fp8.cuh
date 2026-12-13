// Fused NVLS pull all-reduce + row-sharded residual add + optional RMSNorm + optional
// group-128 FP8 E4M3 quantization (Mistral Large 4 prefill pull fusion).
//
// Exports three modes over PullLauncher<kUsePDL, 1, 2>:
//   1. all_reduce_add_rmsnorm_bf16       : AR -> residual += x (local) -> RMSNorm -> multicast BF16
//   2. all_reduce_add_rmsnorm_fp8_only   : AR -> residual += x (local) -> RMSNorm -> multicast FP8 + scales
//   3. all_reduce_add_residual_capture   : AR -> residual += x (local) -> multicast post-add residual BF16
#include <sgl_kernel/distributed/pull/epilogue/add_rmsnorm_fp8.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::pull {

template <uint32_t kHiddenSize, bool kUsePDL>
void all_reduce_add_rmsnorm_bf16(
    CommunicatorRef comm,
    TensorView partial,
    int64_t partial_mc,
    TensorView residual,
    TensorView norm_weight,
    float eps,
    TensorView out,
    int64_t out_mc,
    int64_t row0,
    int64_t rows,
    int64_t num_blocks,
    int64_t rows_per_group) {
  using Launcher = PullLauncher<kUsePDL, 1, 2>;
  using Epi = AddRMSNormFp8<kHiddenSize, AddRMSNormMode::kBf16Out>;
  CallShape shape;
  shape.verify_tensor(partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, residual, rows, norm_weight, eps, out, out_mc, {}, 0);
  Launcher::template launch<Epi>(comm, shape, epi, partial_mc, row0, rows, num_blocks, rows_per_group);
}

template <uint32_t kHiddenSize, bool kUsePDL>
void all_reduce_add_rmsnorm_fp8_only(
    CommunicatorRef comm,
    TensorView partial,
    int64_t partial_mc,
    TensorView residual,
    TensorView norm_weight,
    float eps,
    TensorView out,
    int64_t out_mc,
    TensorView scales,
    int64_t scales_mc,
    int64_t row0,
    int64_t rows,
    int64_t num_blocks,
    int64_t rows_per_group) {
  using Launcher = PullLauncher<kUsePDL, 1, 2>;
  using Epi = AddRMSNormFp8<kHiddenSize, AddRMSNormMode::kFp8Only>;
  CallShape shape;
  shape.verify_tensor(partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, residual, rows, norm_weight, eps, out, out_mc, scales, scales_mc);
  Launcher::template launch<Epi>(comm, shape, epi, partial_mc, row0, rows, num_blocks, rows_per_group);
}

template <uint32_t kHiddenSize, bool kUsePDL>
void all_reduce_add_residual_capture(
    CommunicatorRef comm,
    TensorView partial,
    int64_t partial_mc,
    TensorView residual,
    TensorView out,
    int64_t out_mc,
    int64_t row0,
    int64_t rows,
    int64_t num_blocks,
    int64_t rows_per_group) {
  using Launcher = PullLauncher<kUsePDL, 1, 2>;
  using Epi = AddRMSNormFp8<kHiddenSize, AddRMSNormMode::kCaptureResidual>;
  CallShape shape;
  shape.verify_tensor(partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, residual, rows, {}, 0.0f, out, out_mc, {}, 0);
  Launcher::template launch<Epi>(comm, shape, epi, partial_mc, row0, rows, num_blocks, rows_per_group);
}

}  // namespace sglang::host::distributed::pull
