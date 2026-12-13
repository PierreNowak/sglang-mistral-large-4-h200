// Direct NVLink P2P Pull AllGatherV (int32) over the decoupled Communicator pull plane.
//
// Each rank writes its variable-length `[rows_per_rank[r], cols]` int32 slice
// directly into its symmetric pull workspace (`pull_bufs[r]`, zero staging copy).
// Every rank then launches this kernel to pull all peers' slices over NVLink P2P
// directly into `out[row_offsets[peer] : row_offsets[peer + 1], :]`.
//
// Performance design (Track 4.5Q-1):
//   - Simultaneous all-peer warp-rotation schedule:
//       512 threads/CTA (16 warps/CTA) partitioned across all `kWorldSize` peers
//       (`kWorldSize in {1, 2, 4, 8}` divides 16 evenly). Every CTA pulls from all
//       remote peers + local rank simultaneously from cycle 0 (zero serialized local
//       copy bubble, no single-peer NVLink credit stall, zero NVSwitch incast).
//   - Contiguous `kUnroll * 512 B` warp chunks (`kUnroll = 8` -> 4 KiB = exact
//     half-row for `cols = 2048`): single DRAM/TLB page per unroll burst.
//   - Cache-hierarchy preservation:
//       * Remote peer reads use `ld.global.nc.L1::no_allocate.v4.u32` (or
//         `ld.global.cs.v4.u32` when `kRemoteLoadHint == 1`).
//       * Local self-copy reads use `ld.global.v4.u32` (keeps hot `pull_bufs[rank]`
//         warm in L2 while remote peers pull from it).
//       * Output stores use `st.global.cs.v4.u32` (streaming evict-first so `out`
//         writes never evict `pull_bufs[rank]` from L2).
//
// Synchronization & buffer safety:
//   - Entry: release/acquire cross-rank barrier (`McBarrier` when NVLS multicast
//     semaphores are mapped, else `Barrier<kWorldSize>`) using disjoint semaphore
//     slots `sem_offset = (pull.capacity >= 2 * num_blocks) ? num_blocks : 0`,
//     followed by `__syncthreads()`.
//   - Exit: `__syncthreads()` followed by a relaxed cross-rank barrier on the same
//     semaphore slots. Guarantees every peer has finished reading `pull_bufs[rank]`
//     before this rank exits and downstream kernels (e.g. `o_proj` writing `mc_out`)
//     overwrite `pull_bufs[rank]`.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

inline constexpr uint32_t kAllGatherVPullBlockSize = 512u;
inline constexpr uint32_t kAllGatherVPullWarpsPerBlock = kAllGatherVPullBlockSize / 32u;  // 16

namespace detail::agv_pull {

// kRemoteLoadHint:
//   0 -> ld.global.nc.L1::no_allocate.v4.u32 (bypass L1, non-coherent path)
//   1 -> ld.global.cs.v4.u32                 (evict-first streaming load)
template <int kRemoteLoadHint>
SGL_DEVICE uint4 ld_remote_v4(const void* ptr) {
#ifndef USE_ROCM
  uint4 v;
  if constexpr (kRemoteLoadHint == 0) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
  } else {
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
  }
  return v;
#else
  return *static_cast<const uint4*>(ptr);
#endif
}

SGL_DEVICE uint4 ld_local_v4(const void* ptr) {
#ifndef USE_ROCM
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *static_cast<const uint4*>(ptr);
#endif
}

SGL_DEVICE void st_stream_v4(void* ptr, const uint4& v) {
#ifndef USE_ROCM
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *static_cast<uint4*>(ptr) = v;
#endif
}

}  // namespace detail::agv_pull

template <uint32_t kWorldSize>
struct AllGatherVPullParams {
  int32_t* __restrict__ out;
  uint32_t cols_vec4;        // cols / 4 (each uint4 vector = 16 B = 4 int32 elements)
  uint32_t max_peer_chunks;  // max_r ceil(peer_rows[r] * cols_vec4 / kChunkVecs)
  uint32_t rank;
  uint32_t sem_offset;
  uint32_t row_offsets[kWorldSize + 1];
  device::distributed::PullWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize, bool kUseMcBarrier, uint32_t kUnroll = 8u, int kRemoteLoadHint = 0>
__global__ __launch_bounds__(kAllGatherVPullBlockSize, 1) void nvlink_allgatherv_pull_int32_kernel(
    const __grid_constant__ AllGatherVPullParams<kWorldSize> p) {
  static_assert(kWorldSize == 1u || kWorldSize == 2u || kWorldSize == 4u || kWorldSize == 8u);
  static_assert(kUnroll == 4u || kUnroll == 8u);
  using namespace device;
  using namespace detail::agv_pull;

  constexpr uint32_t kChunkVecs = kUnroll * 32u;
  constexpr uint32_t kWorldMask = kWorldSize - 1u;
  constexpr uint32_t kGroupsPerBlock = kAllGatherVPullWarpsPerBlock / kWorldSize;

  const uint32_t sem_idx = p.sem_offset + blockIdx.x;

  // Entry release/acquire barrier: publishes local writes into pull_bufs[rank]
  // and acquires all peers' writes into pull_bufs[peer].
  if constexpr (kUseMcBarrier && kWorldSize > 1u) {
    const auto barrier =
        distributed::McBarrier{p.ws.semaphores[p.rank], p.ws.mc_semaphore, kWorldSize, sem_idx};
    barrier.arrive_rel_acq();
  } else {
    const auto barrier = distributed::Barrier<kWorldSize>{p.ws.semaphores.data(), p.rank, sem_idx};
    barrier.arrive_rel_acq();
  }
  __syncthreads();

  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane_id = threadIdx.x & 31u;
  const uint32_t global_warp_id = blockIdx.x * kAllGatherVPullWarpsPerBlock + warp_in_block;
  const uint32_t num_groups = gridDim.x * kGroupsPerBlock;
  const uint32_t group_id = global_warp_id / kWorldSize;
  const uint32_t r0 = global_warp_id & kWorldMask;

  const uint32_t cols_vec4 = p.cols_vec4;
  uint4* __restrict__ out_vec4 = reinterpret_cast<uint4*>(p.out);

  // Exact bijection across all (peer, chunk) pairs:
  //   - Every CTA simultaneously pulls from all remote peers + local rank.
  //   - Every warp rotates across all ranks (1/W local + (W-1)/W remote),
  //     hiding the local HBM self-copy behind NVLink peer transfers.
  //   - `peer` is warp-uniform (no divergence, uniform base pointers in UR).
  for (uint32_t it = 0u, c = group_id; c < p.max_peer_chunks; ++it, c += num_groups) {
    const uint32_t k = (r0 + it) & kWorldMask;
    const uint32_t peer = (p.rank + k) & kWorldMask;
    const uint32_t row_lo = p.row_offsets[peer];
    const uint32_t row_hi = p.row_offsets[peer + 1u];
    const uint32_t peer_rows = row_hi - row_lo;
    const uint32_t peer_vecs = peer_rows * cols_vec4;
    const uint32_t whole_chunks = peer_vecs / kChunkVecs;
    const uint32_t peer_chunks = (peer_vecs + (kChunkVecs - 1u)) / kChunkVecs;
    if (c >= peer_chunks) continue;

    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(p.ws.workspaces[peer]);
    uint4* __restrict__ dst = out_vec4 + static_cast<size_t>(row_lo) * cols_vec4;
    if (c < whole_chunks) {
      const size_t base = static_cast<size_t>(c) * kChunkVecs + lane_id;
      uint4 regs[kUnroll];
      if constexpr (kWorldSize == 1u) {
#pragma unroll
        for (uint32_t u = 0u; u < kUnroll; ++u) {
          regs[u] = ld_local_v4(src + base + u * 32u);
        }
      } else {
        if (peer == p.rank) {
#pragma unroll
          for (uint32_t u = 0u; u < kUnroll; ++u) {
            regs[u] = ld_local_v4(src + base + u * 32u);
          }
        } else {
#pragma unroll
          for (uint32_t u = 0u; u < kUnroll; ++u) {
            regs[u] = ld_remote_v4<kRemoteLoadHint>(src + base + u * 32u);
          }
        }
      }
#pragma unroll
      for (uint32_t u = 0u; u < kUnroll; ++u) {
        st_stream_v4(dst + base + u * 32u, regs[u]);
      }
    } else {
      // Tail chunk (< kChunkVecs remaining vectors).
      const uint32_t v_start = c * kChunkVecs;
      for (uint32_t v = v_start + lane_id; v < peer_vecs; v += 32u) {
        uint4 val;
        if constexpr (kWorldSize == 1u) {
          val = ld_local_v4(src + v);
        } else {
          val = (peer == p.rank) ? ld_local_v4(src + v) : ld_remote_v4<kRemoteLoadHint>(src + v);
        }
        st_stream_v4(dst + v, val);
      }
    }
  }

  // Exit relaxed barrier: guarantees all peers have finished reading pull_bufs[rank]
  // before this rank exits and lets downstream kernels (e.g. o_proj mc_out) overwrite it.
  __syncthreads();
  if constexpr (kUseMcBarrier && kWorldSize > 1u) {
    const auto barrier =
        distributed::McBarrier{p.ws.semaphores[p.rank], p.ws.mc_semaphore, kWorldSize, sem_idx};
    barrier.arrive_relaxed();
  } else {
    const auto barrier = distributed::Barrier<kWorldSize>{p.ws.semaphores.data(), p.rank, sem_idx};
    barrier.arrive_relaxed();
  }
}

template <uint32_t kWorldSize, uint32_t kUnroll = 8u, int kRemoteLoadHint = 0>
struct NvlinkAllGatherVPull {
  static_assert(kWorldSize == 1u || kWorldSize == 2u || kWorldSize == 4u || kWorldSize == 8u);
  static_assert(kWorldSize <= device::distributed::kMaxWorldSize);
  static_assert(kUnroll == 4u || kUnroll == 8u);
  static_assert(kRemoteLoadHint == 0 || kRemoteLoadHint == 1);
  static_assert(std::is_trivially_copyable_v<AllGatherVPullParams<kWorldSize>>);

  static constexpr uint32_t kChunkVecs = kUnroll * 32u;

  using CommunicatorRef = host::distributed::CommunicatorRef;
  using TensorView = tvm::ffi::TensorView;

  static void populate_chunk_params(
      AllGatherVPullParams<kWorldSize>& params,
      uint32_t cols_vec4,
      uint32_t max_peer_vecs) {
    params.cols_vec4 = cols_vec4;
    params.max_peer_chunks = (max_peer_vecs + (kChunkVecs - 1u)) / kChunkVecs;
  }

  /// World-uniform adaptive CTA count: never exceeds `num_blocks_arg`, `capacity`,
  /// or the number of CTAs needed to keep all warps busy on small payloads.
  static uint32_t compute_num_blocks(
      uint32_t num_blocks_arg, uint32_t capacity, uint32_t max_peer_chunks) {
    const uint64_t total_work_warps = static_cast<uint64_t>(max_peer_chunks) * kWorldSize;
    const uint64_t needed_blocks_u64 =
        std::max<uint64_t>(1ull, (total_work_warps + kAllGatherVPullWarpsPerBlock - 1ull) / kAllGatherVPullWarpsPerBlock);
    const uint32_t needed_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(needed_blocks_u64, static_cast<uint64_t>(capacity)));
    return std::min(std::min(num_blocks_arg, capacity), needed_blocks);
  }

  static void run(
      const CommunicatorRef comm_ref,
      const TensorView out,
      const tvm::ffi::Array<int64_t> row_offsets_arr,
      const int64_t num_blocks_arg) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize)
        << "Communicator world_size " << comm.get_world_size() << " != " << kWorldSize;

    auto total_rows_sym = SymbolicSize{"total_rows"};
    auto cols_sym = SymbolicSize{"cols"};
    TensorMatcher({total_rows_sym, cols_sym})
        .with_dtype<int32_t>()
        .with_device<kDLGPU>()
        .ensure_alignment(16)
        .verify(out);

    const int64_t total_rows = total_rows_sym.unwrap();
    const int64_t cols = cols_sym.unwrap();
    CHECK_HOST(cols > 0 && cols % 4 == 0) << "cols must be a positive multiple of 4, got " << cols;
    CHECK_HOST(static_cast<uint32_t>(row_offsets_arr.size()) == kWorldSize + 1)
        << "row_offsets must have length " << (kWorldSize + 1) << ", got " << row_offsets_arr.size();

    uint32_t row_offsets[kWorldSize + 1];
    int64_t max_peer_rows = 0;
    for (uint32_t r = 0; r <= kWorldSize; ++r) {
      const int64_t v = row_offsets_arr[r];
      CHECK_HOST(v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
          << "Invalid row_offsets[" << r << "] = " << v;
      row_offsets[r] = static_cast<uint32_t>(v);
      if (r == 0) {
        CHECK_HOST(v == 0) << "row_offsets[0] must be 0, got " << v;
      } else {
        CHECK_HOST(v >= row_offsets_arr[r - 1])
            << "row_offsets must be non-decreasing at index " << r;
        const int64_t peer_rows = v - row_offsets_arr[r - 1];
        max_peer_rows = std::max(max_peer_rows, peer_rows);
      }
    }
    CHECK_HOST(row_offsets_arr[kWorldSize] == total_rows)
        << "row_offsets[" << kWorldSize << "] (" << row_offsets_arr[kWorldSize]
        << ") != out.size(0) (" << total_rows << ")";

    if (total_rows == 0) return;

    const int64_t cols_vec4_i64 = cols / 4;
    CHECK_HOST(cols_vec4_i64 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
    CHECK_HOST(
        max_peer_rows * cols_vec4_i64 <=
        static_cast<int64_t>(std::numeric_limits<uint32_t>::max() - kChunkVecs))
        << "Per-peer vector count exceeds uint32_t range";
    const int64_t max_peer_bytes = max_peer_rows * cols * static_cast<int64_t>(sizeof(int32_t));

    const auto& pull = comm.get_pull_obj();
    CHECK_HOST(pull.capacity > 0) << "Pull plane has no semaphores";
    CHECK_HOST(num_blocks_arg > 0) << "num_blocks must be positive, got " << num_blocks_arg;
    const auto ws = pull.get_workspace<kWorldSize>(max_peer_bytes);
    for (uint32_t r = 0; r < kWorldSize; ++r) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(ws.workspaces[r]) % 16 == 0)
          << "Pull workspace for rank " << r << " is not 16-byte aligned";
    }

    AllGatherVPullParams<kWorldSize> params{};
    params.out = static_cast<int32_t*>(out.data_ptr());
    populate_chunk_params(
        params,
        static_cast<uint32_t>(cols_vec4_i64),
        static_cast<uint32_t>(max_peer_rows * cols_vec4_i64));
    const uint32_t num_blocks = compute_num_blocks(
        static_cast<uint32_t>(num_blocks_arg), pull.capacity, params.max_peer_chunks);
    const uint32_t sem_offset = (pull.capacity >= 2u * num_blocks) ? num_blocks : 0u;
    params.rank = pull.rank;
    params.sem_offset = sem_offset;
    for (uint32_t r = 0; r <= kWorldSize; ++r) {
      params.row_offsets[r] = row_offsets[r];
    }
    params.ws = ws;

    const auto stream = LaunchKernel::resolve_device(out.device());
    if constexpr (kWorldSize > 1u) {
      if (ws.mc_semaphore != nullptr) {
        LaunchKernel(num_blocks, kAllGatherVPullBlockSize, stream)(
            nvlink_allgatherv_pull_int32_kernel<kWorldSize, true, kUnroll, kRemoteLoadHint>,
            params);
        return;
      }
    }
    LaunchKernel(num_blocks, kAllGatherVPullBlockSize, stream)(
        nvlink_allgatherv_pull_int32_kernel<kWorldSize, false, kUnroll, kRemoteLoadHint>,
        params);
  }

  /// Query compiled kernel resource attributes for diagnostics/preflight tests.
  /// Returns 6 values:
  ///   [mc_regs, mc_smem, mc_local, uc_regs, uc_smem, uc_local].
  static tvm::ffi::Array<int64_t> get_kernel_attrs() {
    tvm::ffi::Array<int64_t> attrs;
    attrs.reserve(6);
#ifndef USE_ROCM
    auto push_attr = [&](auto fn) {
      cudaFuncAttributes attr{};
      CHECK_CUDA(::cudaFuncGetAttributes(&attr, fn));
      attrs.push_back(static_cast<int64_t>(attr.numRegs));
      attrs.push_back(static_cast<int64_t>(attr.sharedSizeBytes));
      attrs.push_back(static_cast<int64_t>(attr.localSizeBytes));
    };
    push_attr(nvlink_allgatherv_pull_int32_kernel<kWorldSize, true, kUnroll, kRemoteLoadHint>);
    push_attr(nvlink_allgatherv_pull_int32_kernel<kWorldSize, false, kUnroll, kRemoteLoadHint>);
#else
    for (int i = 0; i < 6; ++i) attrs.push_back(0);
#endif
    return attrs;
  }

  /// Single-GPU self-test entry point (`kWorldSize == 1`) that exercises
  /// entry/exit `Barrier<1>`, `__grid_constant__` params, and unrolled streaming
  /// `uint4` bursts + tail loops without requiring multi-GPU IPC.
  static void run_local_selftest(
      const TensorView src_buf,
      const TensorView sem_buf,
      const TensorView out,
      const tvm::ffi::Array<int64_t> row_offsets_arr,
      const int64_t num_blocks_arg) {
    static_assert(kWorldSize == 1u, "run_local_selftest is only for kWorldSize == 1");
    using namespace host;
    auto src_bytes_sym = SymbolicSize{"src_bytes"};
    auto sem_cap_sym = SymbolicSize{"sem_capacity"};
    auto total_rows_sym = SymbolicSize{"total_rows"};
    auto cols_sym = SymbolicSize{"cols"};
    auto dev_sym = SymbolicDevice{};
    dev_sym.set_options<kDLGPU>();

    TensorMatcher({src_bytes_sym})
        .with_dtype<uint8_t>()
        .with_device(dev_sym)
        .ensure_alignment(16)
        .verify(src_buf);
    TensorMatcher({sem_cap_sym, static_cast<int64_t>(sizeof(device::distributed::Semaphore))})
        .with_dtype<uint8_t>()
        .with_device(dev_sym)
        .ensure_alignment(128)
        .verify(sem_buf);
    TensorMatcher({total_rows_sym, cols_sym})
        .with_dtype<int32_t>()
        .with_device(dev_sym)
        .ensure_alignment(16)
        .verify(out);

    const int64_t total_rows = total_rows_sym.unwrap();
    const int64_t cols = cols_sym.unwrap();
    const uint32_t capacity = static_cast<uint32_t>(sem_cap_sym.unwrap());
    CHECK_HOST(cols > 0 && cols % 4 == 0) << "cols must be a positive multiple of 4, got " << cols;
    CHECK_HOST(row_offsets_arr.size() == 2) << "Expected 2 row_offsets for world_size=1";
    CHECK_HOST(row_offsets_arr[0] == 0 && row_offsets_arr[1] == total_rows);
    if (total_rows == 0) return;

    const int64_t need_bytes = total_rows * cols * static_cast<int64_t>(sizeof(int32_t));
    CHECK_HOST(src_bytes_sym.unwrap() >= need_bytes)
        << "src_buf too small: " << src_bytes_sym.unwrap() << " < " << need_bytes;
    CHECK_HOST(capacity > 0 && num_blocks_arg > 0);

    AllGatherVPullParams<1> params{};
    params.out = static_cast<int32_t*>(out.data_ptr());
    populate_chunk_params(
        params,
        static_cast<uint32_t>(cols / 4),
        static_cast<uint32_t>(total_rows * (cols / 4)));
    const uint32_t num_blocks = compute_num_blocks(
        static_cast<uint32_t>(num_blocks_arg), capacity, params.max_peer_chunks);
    const uint32_t sem_offset = (capacity >= 2u * num_blocks) ? num_blocks : 0u;
    params.rank = 0u;
    params.sem_offset = sem_offset;
    params.row_offsets[0] = 0u;
    params.row_offsets[1] = static_cast<uint32_t>(total_rows);
    params.ws.workspaces[0] = static_cast<uint8_t*>(src_buf.data_ptr());
    params.ws.semaphores[0] = static_cast<device::distributed::Semaphore*>(sem_buf.data_ptr());
    params.ws.mc_semaphore = nullptr;
    params.ws.mc_workspace = nullptr;

    const auto stream = LaunchKernel::resolve_device(out.device());
    LaunchKernel(num_blocks, kAllGatherVPullBlockSize, stream)(
        nvlink_allgatherv_pull_int32_kernel<1, false, kUnroll, kRemoteLoadHint>, params);
  }
};

}  // namespace sglang
