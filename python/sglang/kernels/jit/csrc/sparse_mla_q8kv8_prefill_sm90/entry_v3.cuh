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

// Separate JIT dispatch entry for V3 SM90 Q8KV8 Union-8 sparse MLA prefill kernel.
// Keeps V2 (entry.cuh / kernel.cuh) 100% untouched and compiles lazily only when V3 is enabled.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "kernel_v3.cuh"
#include <cmath>
#include <cstdint>
#include <limits>

namespace sglang {

namespace sparse_mla_q8kv8_v3 {

using tvm::ffi::TensorView;

inline constexpr int64_t kHeadBlock = 64;
inline constexpr int64_t kDimV = 512;

inline void run_union8(
    TensorView q,
    TensorView kv,
    TensorView indices,
    TensorView ubits,
    TensorView q_scale,
    TensorView kv_scale,
    TensorView topk_length,
    TensorView out,
    TensorView max_logits,
    TensorView lse,
    double sm_scale) {
  using namespace host;

  auto device = SymbolicDevice{};
  auto s_q = SymbolicSize{"s_q"};
  auto h_q = SymbolicSize{"h_q"};
  auto d_qk = SymbolicSize{"d_qk"};
  auto topk_sym = SymbolicSize{"topk"};
  device.set_options<kDLCUDA>();

  TensorMatcher({s_q, h_q, d_qk})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .verify(q);
  TensorMatcher({-1, 1, d_qk})
      .with_strides({-1, -1, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(kv);
  TensorMatcher({s_q, 1, topk_sym})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(indices);
  TensorMatcher({s_q, 1, topk_sym})
      .with_dtype<int32_t, uint8_t>()
      .with_device(device)
      .verify(ubits);
  TensorMatcher({s_q})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(topk_length);
  int64_t out_real_t = 0;
  const bool direct_unpadded_out = (out.dim() == 3 && out.size(1) == 8);
  if (direct_unpadded_out) {
    auto out_t = SymbolicSize{"out_t"};
    TensorMatcher({out_t, 8, kDimV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    out_real_t = out_t.unwrap();
  } else {
    TensorMatcher({s_q, h_q, kDimV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
  }
  TensorMatcher({s_q, h_q})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(max_logits)
      .verify(lse);
  for (const auto& scale : {q_scale, kv_scale}) {
    CHECK_HOST(scale.numel() == 1 && is_type<fp32_t>(scale.dtype())) << "q_scale / kv_scale must be one fp32 element";
    device.verify(scale.device());
  }

  const int64_t num_q = s_q.unwrap();
  const int64_t num_heads = h_q.unwrap();
  const int64_t head_dim = d_qk.unwrap();
  const int64_t topk = topk_sym.unwrap();
  const int64_t num_kv = kv.size(0);
  const int64_t kv_stride_0 = num_kv > 1 ? kv.stride(0) : head_dim;
  CHECK_HOST(kv_stride_0 >= head_dim) << "kv.stride(0) (" << kv_stride_0 << ") must be >= d_qk (" << head_dim << ")";
  CHECK_HOST(num_heads == kHeadBlock)
      << "V3 union8 mode requires h_q == 64 (8 tokens x 8 local heads), got " << num_heads;
  CHECK_HOST(head_dim == 512 || head_dim == 576) << "d_qk must be 512 or 576, got " << head_dim;
  CHECK_HOST(topk > 0) << "topk must be positive, got " << topk;
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  if (direct_unpadded_out) {
    CHECK_HOST(num_q == (out_real_t + 7) / 8)
        << "s_q (NG=" << num_q << ") must equal ceil(out_t / 8) for out_t=" << out_real_t;
    CHECK_HOST(out_real_t <= kMaxInt32)
        << "sparse_mla_q8kv8_v3 prefill: out_t too large for 32-bit offsets";
  }
  CHECK_HOST(num_kv <= kMaxInt32 && num_q * topk <= kMaxInt32 && num_q * num_heads <= kMaxInt32)
      << "sparse_mla_q8kv8_v3 prefill: shape too large for 32-bit offsets";
  if (num_q == 0 || (direct_unpadded_out && out_real_t == 0)) return;

  const bool ubits_is_u8 = is_type<uint8_t>(ubits.dtype());

  SparseMlaQ8Kv8PrefillParams params{};
  params.s_q = static_cast<int>(num_q);
  params.s_kv = static_cast<int>(num_kv);
  params.h_q = static_cast<int>(num_heads);
  params.h_kv = 1;
  params.d_qk = static_cast<int>(head_dim);
  params.d_v = static_cast<int>(kDimV);
  params.topk = static_cast<int>(topk);
  params.sm_scale_div_log2 = static_cast<float>(sm_scale) * static_cast<float>(M_LOG2E);

  params.q = static_cast<const uint8_t*>(q.data_ptr());
  params.kv = static_cast<const uint8_t*>(kv.data_ptr());
  params.indices = static_cast<int*>(indices.data_ptr());
  params.ubits = ubits_is_u8 ? nullptr : static_cast<const int*>(ubits.data_ptr());
  params.ubits_u8 = ubits_is_u8 ? static_cast<const uint8_t*>(ubits.data_ptr()) : nullptr;
  params.attn_sink = nullptr;
  params.topk_length = static_cast<int*>(topk_length.data_ptr());
  params.q_nope_bf16 = nullptr;
  params.q_rope_bf16 = nullptr;
  params.real_num_tokens = direct_unpadded_out ? static_cast<int>(out_real_t) : 0;
  params.q_scale_ptr = static_cast<const float*>(q_scale.data_ptr());
  params.kv_scale_ptr = static_cast<const float*>(kv_scale.data_ptr());

  params.stride_q_s_q = static_cast<int>(num_heads * head_dim);
  params.stride_q_h_q = static_cast<int>(head_dim);
  params.stride_kv_s_kv = kv_stride_0;
  params.stride_kv_h_kv = static_cast<int>(head_dim);
  params.stride_indices_s_q = static_cast<int>(topk);
  params.stride_indices_h_kv = static_cast<int>(topk);

  params.out = static_cast<cutlass::bfloat16_t*>(out.data_ptr());
  params.max_logits = static_cast<float*>(max_logits.data_ptr());
  params.lse = static_cast<float*>(lse.data_ptr());

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (head_dim == 512) {
    sm90::fwd_v3::run_sparse_mla_q8kv8_prefill_v3_kernel<512>(params, stream);
  } else {
    sm90::fwd_v3::run_sparse_mla_q8kv8_prefill_v3_kernel<576>(params, stream);
  }
}

inline void run_union8_bf16q(
    TensorView q_nope,
    TensorView q_rope,
    TensorView kv,
    TensorView indices,
    TensorView ubits,
    TensorView q_scale,
    TensorView kv_scale,
    TensorView topk_length,
    TensorView out,
    TensorView max_logits,
    TensorView lse,
    double sm_scale) {
  using namespace host;

  auto device = SymbolicDevice{};
  auto real_t = SymbolicSize{"real_t"};
  auto d_nope = SymbolicSize{"d_nope"};
  auto s_q = SymbolicSize{"s_q"};
  auto d_qk = SymbolicSize{"d_qk"};
  auto topk_sym = SymbolicSize{"topk"};
  device.set_options<kDLCUDA>();

  TensorMatcher({real_t, 8, d_nope})
      .with_strides({-1, -1, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(q_nope);

  const bool has_q_rope = q_rope.dim() == 3 && q_rope.size(2) > 0;
  const int64_t num_real_t = real_t.unwrap();
  const int64_t nope_dim = d_nope.unwrap();
  int64_t head_dim = nope_dim;
  if (has_q_rope) {
    CHECK_HOST(nope_dim == 512) << "split q_nope/q_rope requires d_nope == 512, got " << nope_dim;
    TensorMatcher({real_t, 8, 64})
        .with_strides({-1, -1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q_rope);
    head_dim = 576;
  } else {
    CHECK_HOST(nope_dim == 512 || nope_dim == 576)
        << "V3 union8_bf16q without q_rope requires q_nope last dim 512 or 576, got " << nope_dim;
  }

  TensorMatcher({-1, 1, d_qk})
      .with_strides({-1, -1, 1})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(kv);
  CHECK_HOST(d_qk.unwrap() == head_dim)
      << "kv last dim (" << d_qk.unwrap() << ") must match Q head_dim (" << head_dim << ")";

  TensorMatcher({s_q, 1, topk_sym})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(indices);
  TensorMatcher({s_q, 1, topk_sym})
      .with_dtype<int32_t, uint8_t>()
      .with_device(device)
      .verify(ubits);
  TensorMatcher({s_q})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(topk_length);
  if (out.dim() == 3 && out.size(1) == 8) {
    TensorMatcher({real_t, 8, kDimV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
  } else {
    TensorMatcher({s_q, kHeadBlock, kDimV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
  }
  TensorMatcher({s_q, kHeadBlock})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(max_logits)
      .verify(lse);
  for (const auto& scale : {q_scale, kv_scale}) {
    CHECK_HOST(scale.numel() == 1 && is_type<fp32_t>(scale.dtype())) << "q_scale / kv_scale must be one fp32 element";
    device.verify(scale.device());
  }

  const int64_t num_q = s_q.unwrap();
  const int64_t topk = topk_sym.unwrap();
  const int64_t num_kv = kv.size(0);
  const int64_t kv_stride_0 = num_kv > 1 ? kv.stride(0) : head_dim;
  CHECK_HOST(kv_stride_0 >= head_dim) << "kv.stride(0) (" << kv_stride_0 << ") must be >= d_qk (" << head_dim << ")";
  CHECK_HOST(num_q == (num_real_t + 7) / 8)
      << "s_q (NG=" << num_q << ") must equal ceil(T / 8) for T=" << num_real_t;
  CHECK_HOST(topk > 0) << "topk must be positive, got " << topk;
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  CHECK_HOST(
      num_kv <= kMaxInt32 && num_q * topk <= kMaxInt32 && num_q * kHeadBlock <= kMaxInt32 && num_real_t <= kMaxInt32)
      << "sparse_mla_q8kv8_v3 prefill union8_bf16q: shape too large for 32-bit offsets";
  if (num_q == 0 || num_real_t == 0) return;

  const bool ubits_is_u8 = is_type<uint8_t>(ubits.dtype());

  SparseMlaQ8Kv8PrefillParams params{};
  params.s_q = static_cast<int>(num_q);
  params.s_kv = static_cast<int>(num_kv);
  params.h_q = static_cast<int>(kHeadBlock);
  params.h_kv = 1;
  params.d_qk = static_cast<int>(head_dim);
  params.d_v = static_cast<int>(kDimV);
  params.topk = static_cast<int>(topk);
  params.sm_scale_div_log2 = static_cast<float>(sm_scale) * static_cast<float>(M_LOG2E);

  params.q = nullptr;
  params.kv = static_cast<const uint8_t*>(kv.data_ptr());
  params.indices = static_cast<int*>(indices.data_ptr());
  params.ubits = ubits_is_u8 ? nullptr : static_cast<const int*>(ubits.data_ptr());
  params.ubits_u8 = ubits_is_u8 ? static_cast<const uint8_t*>(ubits.data_ptr()) : nullptr;
  params.attn_sink = nullptr;
  params.topk_length = static_cast<int*>(topk_length.data_ptr());

  params.q_nope_bf16 = static_cast<const cutlass::bfloat16_t*>(q_nope.data_ptr());
  params.q_rope_bf16 = has_q_rope ? static_cast<const cutlass::bfloat16_t*>(q_rope.data_ptr()) : nullptr;
  params.real_num_tokens = static_cast<int>(num_real_t);
  params.stride_q_nope_t = q_nope.stride(0);
  params.stride_q_nope_h = q_nope.stride(1);
  params.stride_q_rope_t = has_q_rope ? q_rope.stride(0) : 0;
  params.stride_q_rope_h = has_q_rope ? q_rope.stride(1) : 0;

  params.q_scale_ptr = static_cast<const float*>(q_scale.data_ptr());
  params.kv_scale_ptr = static_cast<const float*>(kv_scale.data_ptr());

  params.stride_q_s_q = static_cast<int>(kHeadBlock * head_dim);
  params.stride_q_h_q = static_cast<int>(head_dim);
  params.stride_kv_s_kv = kv_stride_0;
  params.stride_kv_h_kv = static_cast<int>(head_dim);
  params.stride_indices_s_q = static_cast<int>(topk);
  params.stride_indices_h_kv = static_cast<int>(topk);

  params.out = static_cast<cutlass::bfloat16_t*>(out.data_ptr());
  params.max_logits = static_cast<float*>(max_logits.data_ptr());
  params.lse = static_cast<float*>(lse.data_ptr());

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (head_dim == 512) {
    sm90::fwd_v3::run_sparse_mla_q8kv8_prefill_v3_kernel<512>(params, stream);
  } else {
    sm90::fwd_v3::run_sparse_mla_q8kv8_prefill_v3_kernel<576>(params, stream);
  }
}

}  // namespace sparse_mla_q8kv8_v3

void sparse_prefill_q8kv8_v3_dispatch_union8(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView q_scale,
    tvm::ffi::TensorView kv_scale,
    tvm::ffi::TensorView topk_length,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView max_logits,
    tvm::ffi::TensorView lse,
    double sm_scale) {
  sparse_mla_q8kv8_v3::run_union8(
      q, kv, indices, ubits, q_scale, kv_scale, topk_length, out, max_logits, lse, sm_scale);
}

void sparse_prefill_q8kv8_v3_dispatch_union8_bf16q(
    tvm::ffi::TensorView q_nope,
    tvm::ffi::TensorView q_rope,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView ubits,
    tvm::ffi::TensorView q_scale,
    tvm::ffi::TensorView kv_scale,
    tvm::ffi::TensorView topk_length,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView max_logits,
    tvm::ffi::TensorView lse,
    double sm_scale) {
  sparse_mla_q8kv8_v3::run_union8_bf16q(
      q_nope, q_rope, kv, indices, ubits, q_scale, kv_scale, topk_length, out, max_logits, lse, sm_scale);
}

}  // namespace sglang
