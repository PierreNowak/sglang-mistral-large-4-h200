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

#pragma once

#include <cutlass/bfloat16.h>

#include <cstdint>

struct SparseMlaBf16UnionVerifyParams {
  // Batch and problem dimensions
  int bs;           // Number of requests (gridDim.x); total query tokens = bs * 4
  int num_splits;   // Split-K factor S (gridDim.y)
  int s_kv;         // Total physical KV pool slots
  int d_qk;         // Active QK head dim: 512 (NoPE) or 576 (RoPE)
  int d_v;          // Value head dim: 512
  int max_u;        // Stride between requests in uidx/ubits (= 4 * topk)
  float sm_scale_div_log2;  // sm_scale * log2(e)

  // Inputs (BF16 Q + BF16 paged KV + dedup union table)
  const cutlass::bfloat16_t* __restrict__ q_nope;  // [bs * 4, 8, 512 or 576]
  const cutlass::bfloat16_t* __restrict__ q_rope;  // [bs * 4, 8, 64] or nullptr
  const cutlass::bfloat16_t* __restrict__ kv;      // [s_kv, 1, kv_dim] (kv_dim >= d_qk)
  const int32_t* __restrict__ uidx;                // [bs, max_u] physical KV slot IDs
  const uint8_t* __restrict__ ubits;               // [bs, max_u] 4-bit ownership mask per KV slot
  const int32_t* __restrict__ ulen;                // [bs] unique KV token count per request

  // Input strides (in elements)
  int64_t stride_q_nope_t;
  int64_t stride_q_nope_h;
  int64_t stride_q_rope_t;
  int64_t stride_q_rope_h;
  int64_t stride_kv_s_kv;

  // Split-K partial outputs (FP32, contiguous [bs, num_splits, 32, 512] and [bs, num_splits, 32])
  float* __restrict__ o_partial;
  float* __restrict__ lse_partial;
};
