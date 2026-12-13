"""1-pass SMEM union-dedup for DeepSeek Sparse Attention (DSA).

Supports two modes:
  1. Direct-indexed SMEM bitmask fast path (``num_kv_tokens <= 131072``):
     tiered SMEM (16 / 32 / 64 / 128 KB), zero hashing / atomicCAS, 6-8 CTAs/SM
     at <= 32K context, and ``uidx`` strictly sorted in ascending KV order.
  2. Open-addressed SMEM hash-table fallback (arbitrary KV length).

Kernel source: ``kernels/jit/csrc/attention/dsa_union_dedup.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_G = (2, 4, 8)
_MAX_GK = 16384
_HASH_BLOCK_THREADS = 512
_MAX_BITMASK_KV = 131072


def can_use_cuda_union_dedup(G: int, K: int) -> bool:
    """Return True if ``(G, K)`` fits the SMEM open-addressed hash table (load factor <= 0.5)."""
    return G in _SUPPORTED_G and K > 0 and G * K <= _MAX_GK


def _select_hash_cap(gk: int) -> int:
    if gk <= 2048:
        return 4096
    if gk <= 4096:
        return 8192
    if gk <= 8192:
        return 16384
    if gk <= 16384:
        return 32768
    raise ValueError(f"G * K = {gk} exceeds max supported {_MAX_GK}")


def _select_bitmask_tier(num_kv_tokens: int) -> tuple[int, int]:
    """Return ``(max_kv, block_threads)`` tier for the direct-indexed SMEM bitmask kernel."""
    if num_kv_tokens <= 16384:
        return 16384, 256
    if num_kv_tokens <= 32768:
        return 32768, 256
    if num_kv_tokens <= 65536:
        return 65536, 512
    if num_kv_tokens <= 131072:
        return 131072, 512
    raise ValueError(f"num_kv_tokens={num_kv_tokens} exceeds {_MAX_BITMASK_KV}")


def _ubits_cpp_type(ubits_dtype: torch.dtype) -> str:
    if ubits_dtype == torch.int32:
        return "int32_t"
    if ubits_dtype == torch.uint8:
        return "uint8_t"
    raise TypeError(f"Expected ubits_dtype in (torch.int32, torch.uint8), got {ubits_dtype}")


@cache_once
def _jit_dsa_union_dedup_hash_module(G: int, hash_cap: int, ubits_cpp: str) -> Module:
    args = make_cpp_args(G, hash_cap, _HASH_BLOCK_THREADS, ubits_cpp)
    return load_jit(
        "dsa_union_dedup_v2",
        *args,
        cuda_files=["attention/dsa_union_dedup.cuh"],
        cuda_wrappers=[("run", f"sglang::DsaUnionDedupKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_dsa_union_dedup_bitmask_module(
    G: int, max_kv: int, block_threads: int, ubits_cpp: str
) -> Module:
    args = make_cpp_args(G, max_kv, block_threads, ubits_cpp)
    return load_jit(
        "dsa_union_dedup_bitmask_v2",
        *args,
        cuda_files=["attention/dsa_union_dedup.cuh"],
        cuda_wrappers=[("run", f"sglang::DsaUnionDedupBitmaskKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def cuda_union_dedup(
    indices: torch.Tensor,
    G: int,
    *,
    num_kv_tokens: Optional[int] = None,
    ubits_dtype: torch.dtype = torch.int32,
    use_bitmask: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group unique KV indices and ownership bitmasks for ``indices`` ``[T, K]`` (int32).

    Handles arbitrary ``T >= 0`` including ``T % G != 0`` (tokens past ``T`` in
    the final group are skipped). Returns ``(uidx, ubits, ulen)`` matching
    ``_union_dedup`` semantics:
      - ``uidx``:  int32 ``[NG, G * K]`` unique non-negative KV indices in ``[0 .. ulen[g]-1]``
                   (strictly ascending when the bitmask path runs)
      - ``ubits``: ``ubits_dtype`` (int32 or uint8) ``[NG, G * K]`` bit ``i`` set iff
                   token ``g * G + i`` selected that KV index
      - ``ulen``:  int32 ``[NG]`` number of unique valid KV indices in group ``g``

    When ``num_kv_tokens`` is provided with ``0 <= num_kv_tokens <= 131072`` and
    ``use_bitmask=True`` (the default), dispatches the direct-indexed SMEM bitmask
    kernel; otherwise falls back to the SMEM open-addressed hash table kernel.
    """
    if indices.ndim != 2:
        raise ValueError(f"Expected 2D indices [T, K], got shape {tuple(indices.shape)}")
    if indices.dtype != torch.int32:
        raise TypeError(f"Expected int32 indices, got {indices.dtype}")
    if not indices.is_cuda:
        raise ValueError("cuda_union_dedup requires a CUDA tensor")

    ubits_cpp = _ubits_cpp_type(ubits_dtype)
    T, K = indices.shape
    if not can_use_cuda_union_dedup(G, K):
        raise ValueError(
            f"Unsupported (G={G}, K={K}) for cuda_union_dedup "
            f"(requires G in {_SUPPORTED_G}, K > 0, G * K <= {_MAX_GK})"
        )

    if not indices.is_contiguous():
        indices = indices.contiguous()

    NG = (T + G - 1) // G
    uidx = torch.empty((NG, G * K), dtype=torch.int32, device=indices.device)
    ubits = torch.empty((NG, G * K), dtype=ubits_dtype, device=indices.device)
    ulen = torch.empty((NG,), dtype=torch.int32, device=indices.device)

    if NG == 0:
        return uidx, ubits, ulen

    if (
        use_bitmask
        and num_kv_tokens is not None
        and 0 <= num_kv_tokens <= _MAX_BITMASK_KV
    ):
        max_kv, block_threads = _select_bitmask_tier(max(1, num_kv_tokens))
        module = _jit_dsa_union_dedup_bitmask_module(G, max_kv, block_threads, ubits_cpp)
        module.run(indices, uidx, ubits, ulen, int(num_kv_tokens))
        return uidx, ubits, ulen

    module = _jit_dsa_union_dedup_hash_module(G, _select_hash_cap(G * K), ubits_cpp)
    module.run(indices, uidx, ubits, ulen)
    return uidx, ubits, ulen
