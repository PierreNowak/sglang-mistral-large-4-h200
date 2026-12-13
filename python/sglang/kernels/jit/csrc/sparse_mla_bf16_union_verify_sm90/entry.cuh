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

// TVM-FFI JIT dispatch entries for Phase 5B SM90 BF16-KV G=4 Union Verify MLA:
//   1. sparse_mla_bf16_union_verify_dedup   (Kernel 1: page-bucketed SMEM hash dedup)
//   2. sparse_mla_bf16_union_verify_fwd     (Kernel 2: SM90 split-K BF16 attention, D_QK in {512, 576})
//   3. sparse_mla_bf16_union_verify_combine (Kernel 3: L2-resident FP32 -> BF16 split-K combine)

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "dedup.cuh"
#include "kernel.cuh"
#include <cmath>
#include <cstdint>
#include <limits>

namespace sglang {
namespace sparse_mla_bf16_union_verify {

using tvm::ffi::TensorView;

inline constexpr int64_t kVerifyHeads = 8;
inline constexpr int64_t kVerifyRows = 32;  // 4 draft tokens x 8 local heads
inline constexpr int64_t kDimV = 512;

inline void run_fwd(
    TensorView q_nope,
    TensorView q_rope,
    TensorView kv,
    TensorView uidx,
    TensorView ubits,
    TensorView ulen,
    TensorView o_partial,
    TensorView lse_partial,
    double sm_scale) {
  using namespace host;

  auto device = SymbolicDevice{};
  auto q_tokens = SymbolicSize{"q_tokens"};
  auto d_nope = SymbolicSize{"d_nope"};
  auto bs_sym = SymbolicSize{"bs"};
  auto max_u_sym = SymbolicSize{"max_u"};
  auto num_splits_sym = SymbolicSize{"num_splits"};
  auto kv_dim_sym = SymbolicSize{"kv_dim"};
  device.set_options<kDLCUDA>();

  TensorMatcher({q_tokens, kVerifyHeads, d_nope})
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(q_nope);

  const bool has_q_rope = (q_rope.dim() == 3 && q_rope.size(2) > 0);
  const int64_t num_q_tokens = q_tokens.unwrap();
  const int64_t nope_dim = d_nope.unwrap();
  int64_t head_dim = nope_dim;
  if (has_q_rope) {
    CHECK_HOST(nope_dim == 512) << "split q_nope/q_rope requires d_nope == 512, got " << nope_dim;
    TensorMatcher({q_tokens, kVerifyHeads, 64})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q_rope);
    head_dim = 576;
  } else {
    CHECK_HOST(nope_dim == 512 || nope_dim == 576)
        << "q_nope without q_rope requires last dim 512 or 576, got " << nope_dim;
  }

  TensorMatcher({-1, 1, kv_dim_sym})
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(kv);
  const int64_t kv_dim = kv_dim_sym.unwrap();
  CHECK_HOST(kv_dim >= head_dim) << "kv last dim (" << kv_dim << ") must be >= active d_qk (" << head_dim << ")";

  TensorMatcher({bs_sym, max_u_sym}).with_dtype<int32_t>().with_device(device).verify(uidx);
  TensorMatcher({bs_sym, max_u_sym}).with_dtype<uint8_t>().with_device(device).verify(ubits);
  TensorMatcher({bs_sym}).with_dtype<int32_t>().with_device(device).verify(ulen);

  TensorMatcher({bs_sym, num_splits_sym, kVerifyRows, kDimV})
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(o_partial);
  TensorMatcher({bs_sym, num_splits_sym, kVerifyRows})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(lse_partial);

  const int64_t bs = bs_sym.unwrap();
  const int64_t max_u = max_u_sym.unwrap();
  const int64_t num_splits = num_splits_sym.unwrap();
  const int64_t num_kv = kv.size(0);
  const int64_t kv_stride_0 = (num_kv > 1) ? kv.stride(0) : kv_dim;

  CHECK_HOST(num_q_tokens == bs * 4) << "q_tokens (" << num_q_tokens << ") must equal 4 * BS (" << bs * 4 << ")";
  CHECK_HOST(num_splits >= 1) << "num_splits must be >= 1, got " << num_splits;
  CHECK_HOST(max_u >= 1) << "max_u must be >= 1, got " << max_u;
  CHECK_HOST(kv_stride_0 >= head_dim) << "kv.stride(0) (" << kv_stride_0 << ") must be >= d_qk (" << head_dim << ")";

  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  CHECK_HOST(num_kv <= kMaxInt32 && bs <= kMaxInt32 && max_u <= kMaxInt32 && num_splits <= kMaxInt32)
      << "sparse_mla_bf16_union_verify: shape exceeds int32 limits";

  if (bs == 0) {
    return;
  }

  SparseMlaBf16UnionVerifyParams params{};
  params.bs = static_cast<int>(bs);
  params.num_splits = static_cast<int>(num_splits);
  params.s_kv = static_cast<int>(num_kv);
  params.d_qk = static_cast<int>(head_dim);
  params.d_v = static_cast<int>(kDimV);
  params.max_u = static_cast<int>(max_u);
  params.sm_scale_div_log2 = static_cast<float>(sm_scale) * static_cast<float>(M_LOG2E);

  params.q_nope = static_cast<const cutlass::bfloat16_t*>(q_nope.data_ptr());
  params.q_rope = has_q_rope ? static_cast<const cutlass::bfloat16_t*>(q_rope.data_ptr()) : nullptr;
  params.kv = static_cast<const cutlass::bfloat16_t*>(kv.data_ptr());
  params.uidx = static_cast<const int32_t*>(uidx.data_ptr());
  params.ubits = static_cast<const uint8_t*>(ubits.data_ptr());
  params.ulen = static_cast<const int32_t*>(ulen.data_ptr());

  params.stride_q_nope_t = q_nope.stride(0);
  params.stride_q_nope_h = q_nope.stride(1);
  params.stride_q_rope_t = has_q_rope ? q_rope.stride(0) : 0;
  params.stride_q_rope_h = has_q_rope ? q_rope.stride(1) : 0;
  params.stride_kv_s_kv = kv_stride_0;

  params.o_partial = static_cast<float*>(o_partial.data_ptr());
  params.lse_partial = static_cast<float*>(lse_partial.data_ptr());

  const DLDevice dev = device.unwrap();
  const auto stream = LaunchKernel::resolve_device(dev);
  if (head_dim == 512) {
    sm90::bf16_verify::run_sparse_mla_bf16_union_verify_kernel<512>(params, dev, stream);
  } else {
    sm90::bf16_verify::run_sparse_mla_bf16_union_verify_kernel<576>(params, dev, stream);
  }
}

inline void run_combine(
    TensorView o_partial,
    TensorView lse_partial,
    TensorView out) {
  using namespace host;

  auto device = SymbolicDevice{};
  auto bs_sym = SymbolicSize{"bs"};
  auto num_splits_sym = SymbolicSize{"num_splits"};
  auto q_tokens = SymbolicSize{"q_tokens"};
  device.set_options<kDLCUDA>();

  TensorMatcher({bs_sym, num_splits_sym, kVerifyRows, kDimV})
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(o_partial);
  TensorMatcher({bs_sym, num_splits_sym, kVerifyRows})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(lse_partial);
  TensorMatcher({q_tokens, kVerifyHeads, kDimV})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);

  const int64_t bs = bs_sym.unwrap();
  const int64_t num_splits = num_splits_sym.unwrap();
  const int64_t num_q = q_tokens.unwrap();
  CHECK_HOST(num_q == bs * 4) << "out rows (" << num_q << ") must equal 4 * BS (" << bs * 4 << ")";
  CHECK_HOST(num_splits >= 1) << "num_splits must be >= 1, got " << num_splits;

  if (bs == 0) {
    return;
  }

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  sm90::bf16_verify::run_sparse_mla_verify_splitk_combine(
      static_cast<const float*>(o_partial.data_ptr()),
      static_cast<const float*>(lse_partial.data_ptr()),
      static_cast<cutlass::bfloat16_t*>(out.data_ptr()),
      static_cast<int>(bs),
      static_cast<int>(num_splits),
      stream);
}

}  // namespace sparse_mla_bf16_union_verify

void sparse_mla_bf16_union_verify_dedup(
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView uidx,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView ulen) {
  sparse_mla_bf16_union_verify::run_dedup_verify_g4(indices, uidx, ubits, ulen);
}

void sparse_mla_bf16_union_verify_fwd(
    tvm::ffi::TensorView q_nope,
    tvm::ffi::TensorView q_rope,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView uidx,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView ulen,
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView lse_partial,
    double sm_scale) {
  sparse_mla_bf16_union_verify::run_fwd(
      q_nope, q_rope, kv, uidx, ubits, ulen, o_partial, lse_partial, sm_scale);
}

void sparse_mla_bf16_union_verify_combine(
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView lse_partial,
    tvm::ffi::TensorView out) {
  sparse_mla_bf16_union_verify::run_combine(o_partial, lse_partial, out);
}

}  // namespace sglang
