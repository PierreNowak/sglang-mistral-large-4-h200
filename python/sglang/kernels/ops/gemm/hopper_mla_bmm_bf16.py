"""Single-launch SM90 BF16 Batched GEMM for MLA absorbed Q/V projections.

Computes ``out[m, h, n] = sum_k x[m, h, k] * w[h, k, n]`` in BF16 with FP32
accumulation (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``),
matching the exact zero-transpose tensor layouts of ``forward_mla.py`` and
``deepseek_weight_loader.py``:

- ``w_kc`` (``q_nope @ w_kc``):
  ``x = q_nope`` with shape ``[M, H, K]`` (``stride(2) == 1``; non-contiguous
  slices from ``q.split([qk_nope, qk_rope], dim=-1)`` are read directly with
  zero copies), ``w = self.w_kc`` with shape ``[H, K, N]`` (``stride(1) == 1``,
  K-contiguous N-major layout), returning contiguous ``[M, H, N]``.
  At ``H=8, N=512, K in {64, 128, 192}``: ``BLOCK_N = 32`` (4 warps/CTA,
  ``k_split = 1``) -> 128 CTAs (1-wave fill on 132 H200 SMs), zero split-K.
- ``w_vc`` (``attn_output @ w_vc``):
  ``x = attn_output`` with shape ``[M, H, 512]`` (``stride(2) == 1``),
  ``w = self.w_vc`` with shape ``[H, 512, 128]`` (``stride(1) == 1``),
  returning contiguous ``[M, H * 128]``.
  At ``H=8, K=512, N=128``: ``BLOCK_N = 8`` (4 warps/CTA, intra-CTA warp
  ``k_split = 4`` = 128 K/warp, SMEM reduction) -> 128 CTAs, zero global
  split-K and zero ``splitKreduce_kernel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_DEFAULT_MAX_M = 128
_MAX_K = 512
_MIN_K = 32


@cache_once
def _is_sm90_or_newer() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and cuda.sm_version >= 90


def _select_config(h: int, k: int, n: int) -> Optional[tuple[int, int]]:
    """Return ``(n_warps, k_split)`` for ``[M, H, K] @ [H, K, N]`` or None.

    Targeting 4 warps/CTA (128 threads) and ~128 CTAs (1-wave fill on 132 H200
    SMs) with zero global split-K:
    - ``w_kc`` (``H=8, K=64/128/192, N=512``) -> ``(n_warps=4, k_split=1)``
      -> ``BLOCK_N=32``, ``grid=(16, 8) = 128 CTAs``, zero SMEM reduction.
    - ``w_vc`` (``H=8, K=512, N=128``) -> ``(n_warps=1, k_split=4)``
      -> ``BLOCK_N=8``, ``grid=(16, 8) = 128 CTAs``, 128 K/warp SMEM reduce.
    """
    if not (_MIN_K <= k <= _MAX_K and k % 32 == 0 and n >= 8 and n % 8 == 0 and h >= 1):
        return None

    # Prefer intra-CTA warp split-K when K is wide (e.g. w_vc: K=512, N=128)
    # and N/8 * H fills the SMs cleanly with BLOCK_N=8 (n_warps=1, k_split=4).
    if k >= 256 and n <= 256:
        for ks in (4, 2):
            if k % (ks * 32) == 0:
                nw = 4 // ks
                if n % (8 * nw) == 0:
                    return (nw, ks)

    # Prefer zero-reduction N-parallel warps when N is wide (e.g. w_kc: N=512,
    # K=64/128/192 -> n_warps=4, k_split=1 -> BLOCK_N=32, 16 blocks/head).
    for nw in (4, 2, 1):
        if n % (8 * nw) == 0:
            ks = 4 // nw
            if k % (ks * 32) == 0:
                return (nw, ks)

    # General fallback: 1 N-warp with whatever legal k_split fits.
    for ks in (4, 2, 1):
        if k % (ks * 32) == 0:
            return (1, ks)
    return None


@cache_once
def _jit_hopper_mla_bmm_module(
    k: int, n_warps: int, k_split: int, use_pdl: bool
) -> Module:
    args = make_cpp_args(k, n_warps, k_split, use_pdl)
    return load_jit(
        "hopper_mla_bmm_bf16",
        *args,
        cuda_files=["gemm/hopper_mla_bmm_bf16.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::HopperMlaBmmBf16Kernel<{args}>::run"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def can_use_hopper_mla_bmm_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    max_m: int = _DEFAULT_MAX_M,
) -> bool:
    """Return True iff ``x[M, H, K] @ w[H, K, N]`` can run on the SM90 kernel."""
    if not (
        _is_sm90_or_newer()
        and x.is_cuda
        and w.is_cuda
        and x.device == w.device
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.ndim == 3
        and w.ndim == 3
    ):
        return False

    m, h, k = x.shape
    wh, wk, n = w.shape
    if not (1 <= m <= max_m and wh == h and wk == k):
        return False

    if _select_config(h, k, n) is None:
        return False

    # Zero-transpose stride & 16-byte alignment contracts:
    #   x: [M, H, K] with stride(2) == 1, stride(0)/stride(1) % 8 == 0
    #   w: [H, K, N] with stride(1) == 1, stride(0)/stride(2) % 8 == 0
    if x.stride(2) != 1 or w.stride(1) != 1:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    if (m > 1 and x.stride(0) % 8 != 0) or (h > 1 and x.stride(1) % 8 != 0):
        return False
    if (h > 1 and w.stride(0) % 8 != 0) or (n > 1 and w.stride(2) % 8 != 0):
        return False

    return True


def can_use_hopper_mla_bmm_kc(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    *,
    max_m: int = _DEFAULT_MAX_M,
) -> bool:
    """Return True iff ``q_nope[M, H, K] @ w_kc[H, K, N]`` can use the SM90 kernel."""
    return can_use_hopper_mla_bmm_bf16(q_nope, w_kc, max_m=max_m)


def can_use_hopper_mla_bmm_vc(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    *,
    max_m: int = _DEFAULT_MAX_M,
) -> bool:
    """Return True iff ``attn_output[M, H, K] @ w_vc[H, K, N]`` can use the SM90 kernel."""
    return can_use_hopper_mla_bmm_bf16(attn_output, w_vc, max_m=max_m)


def hopper_mla_bmm_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``out[m, h, n] = sum_k x[m, h, k] * w[h, k, n]`` in one SM90 launch.

    Args:
        x: ``[M, H, K]`` BF16 tensor on CUDA with ``stride(2) == 1`` and 16B alignment.
        w: ``[H, K, N]`` static BF16 weight tensor on CUDA with ``stride(1) == 1``
           (K-contiguous) and 16B alignment. Under Hopper PDL, ``w`` is prefetched
           before ``PDLWaitPrimary`` and must therefore be static (not produced by
           an immediately preceding unsynchronized PDL kernel in the same stream).
        out: Optional ``[M, H, N]`` BF16 output tensor with ``stride(2) == 1`` and
             4B alignment. Allocated contiguous if omitted.

    Returns:
        ``out`` of shape ``[M, H, N]`` (BF16).
    """
    m, h, k = x.shape
    n = w.shape[2]
    if out is None:
        out = torch.empty((m, h, n), dtype=torch.bfloat16, device=x.device)
    if m == 0 or h == 0 or n == 0:
        return out

    cfg = _select_config(h, k, n)
    if cfg is None:
        raise ValueError(
            f"hopper_mla_bmm_bf16: unsupported shape H={h}, K={k}, N={n} "
            f"(requires 32 <= K <= {_MAX_K}, K % 32 == 0, N % 8 == 0)"
        )
    n_warps, k_split = cfg
    module = _jit_hopper_mla_bmm_module(k, n_warps, k_split, is_arch_support_pdl())
    module.run(x, w, out)
    return out


def hopper_mla_bmm_kc(
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Absorbed Q projection: ``q_nope[M, H, K] @ w_kc[H, K, N] -> [M, H, N]``.

    Drop-in single-launch replacement for
    ``torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)`` with direct
    contiguous ``[M, H, N]`` output and zero transposes.
    """
    return hopper_mla_bmm_bf16(q_nope, w_kc, out=out)


def hopper_mla_bmm_vc(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Absorbed V projection: ``attn_output[M, H, K] @ w_vc[H, K, N] -> [M, H * N]``.

    Drop-in single-launch replacement for ``forward_mla.py:project_mla_values``:
    writes directly into contiguous ``[M, H * N]`` (ready for ``o_proj``) with
    zero transposes and zero ``splitKreduce_kernel``.
    """
    m, h, _ = attn_output.shape
    n = w_vc.shape[2]
    if out is None:
        out_2d = torch.empty((m, h * n), dtype=torch.bfloat16, device=attn_output.device)
        out_3d = out_2d.view(m, h, n)
        hopper_mla_bmm_bf16(attn_output, w_vc, out=out_3d)
        return out_2d

    if out.ndim == 2:
        if out.shape != (m, h * n) or not out.is_contiguous():
            raise ValueError(
                f"hopper_mla_bmm_vc: 2D out must be contiguous ({m}, {h * n}), "
                f"got shape={tuple(out.shape)} stride={out.stride()}"
            )
        hopper_mla_bmm_bf16(attn_output, w_vc, out=out.view(m, h, n))
        return out
    return hopper_mla_bmm_bf16(attn_output, w_vc, out=out)
