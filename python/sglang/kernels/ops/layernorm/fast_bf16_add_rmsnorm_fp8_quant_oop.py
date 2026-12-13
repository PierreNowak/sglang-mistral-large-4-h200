# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Vectorized 128-bit-aligned out-of-place BF16 AddRMSNorm + per-token
group-128 FP8 quantization (DeepGEMM TMA-aligned column-major FP32 scales)
in Triton.

Updates ``residual`` in-place (``residual = BF16(x + residual)``), optionally
writes the BF16 normed output ``y_bf16`` without overwriting ``x``, and
simultaneously quantizes ``y_bf16`` into ``(y_fp8, y_scale)`` in a single HBM
pass. Designed for SM90 (H200) prefill/extend hidden states (e.g. ``N=6144``)
and compatible with CARv2 zero-copy ``mc_out`` pull workspaces and Breakable
CUDA Graph capture/replay.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    is_musa_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_add_rmsnorm_fp8_group_quant_module(
    hidden_size: int,
    weight_dtype: torch.dtype,
    add_residual: bool,
    write_bf16: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        weight_dtype,
        add_residual,
        write_bf16,
        is_arch_support_pdl(),
    )
    return load_jit(
        "add_rmsnorm_fp8_group_quant",
        *args,
        cuda_files=["elementwise/add_rmsnorm_fp8_group_quant.cuh"],
        cuda_wrappers=[
            (
                "add_rmsnorm_fp8_group_quant",
                f"AddRmsNormFp8GroupQuantKernel<{args}>::run",
            )
        ],
    )


def _is_sm90_cuda_jit_supported() -> bool:
    return (
        not is_hip_runtime()
        and not is_musa_runtime()
        and current_arch().is_sm_at_least(9)
    )


def _prep_cuda_jit_2d_input(x: torch.Tensor) -> torch.Tensor:
    if x.stride(1) != 1 or x.stride(0) % 8 != 0 or x.data_ptr() % 16 != 0:
        return x.contiguous()
    return x


def _prep_cuda_jit_weight(weight: torch.Tensor) -> torch.Tensor:
    if not weight.is_contiguous() or weight.data_ptr() % 16 != 0:
        return weight.contiguous()
    return weight


def _cuda_rmsnorm_fp8_quant_bf16_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale_eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = x.shape
    aligned_m = (m + 3) // 4 * 4
    y_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
    y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale = torch.empty(
        (h // 128, aligned_m), dtype=torch.float32, device=x.device
    ).transpose(-1, -2)[:m, :]
    return y_bf16, y_fp8, y_scale


@register_custom_op(
    op_name="cuda_rmsnorm_fp8_quant_bf16",
    fake_impl=_cuda_rmsnorm_fp8_quant_bf16_fake,
)
def _cuda_rmsnorm_fp8_quant_bf16_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale_eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = x.shape
    aligned_m = (m + 3) // 4 * 4
    num_groups = h // 128
    x_in = _prep_cuda_jit_2d_input(x)
    w_in = _prep_cuda_jit_weight(weight)
    y_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
    y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale_col = torch.empty(
        (num_groups, aligned_m), dtype=torch.float32, device=x.device
    )
    y_scale = y_scale_col.transpose(-1, -2)[:m, :]
    module = _jit_add_rmsnorm_fp8_group_quant_module(h, w_in.dtype, False, True)
    module.add_rmsnorm_fp8_group_quant(
        x_in, None, w_in, y_bf16, y_fp8, y_scale_col, float(eps), float(scale_eps)
    )
    return y_bf16, y_fp8, y_scale


def _cuda_rmsnorm_fp8_quant_only_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale_eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    aligned_m = (m + 3) // 4 * 4
    y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale = torch.empty(
        (h // 128, aligned_m), dtype=torch.float32, device=x.device
    ).transpose(-1, -2)[:m, :]
    return y_fp8, y_scale


@register_custom_op(
    op_name="cuda_rmsnorm_fp8_quant_only",
    fake_impl=_cuda_rmsnorm_fp8_quant_only_fake,
)
def _cuda_rmsnorm_fp8_quant_only_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale_eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    aligned_m = (m + 3) // 4 * 4
    num_groups = h // 128
    x_in = _prep_cuda_jit_2d_input(x)
    w_in = _prep_cuda_jit_weight(weight)
    y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale_col = torch.empty(
        (num_groups, aligned_m), dtype=torch.float32, device=x.device
    )
    y_scale = y_scale_col.transpose(-1, -2)[:m, :]
    module = _jit_add_rmsnorm_fp8_group_quant_module(h, w_in.dtype, False, False)
    module.add_rmsnorm_fp8_group_quant(
        x_in, None, w_in, None, y_fp8, y_scale_col, float(eps), float(scale_eps)
    )
    return y_fp8, y_scale


@triton.jit
def _fused_add_rmsnorm_fp8_quant_oop_3tile_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    s_ptr,
    stride_x,
    stride_r,
    stride_y,
    stride_q,
    stride_s_col,
    eps,
    fp8_max,
    inv_fp8_max,
    scale_eps,
    TILE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    """Unmasked 1-pass 3-tile fused add + RMSNorm + group FP8 quant for
    ``N == 3 * TILE`` (e.g. ``6144 = 3 * 2048``) with ``TILE % GROUP_SIZE == 0``.

    Each thread owns ``TILE / (num_warps * 32) = 8`` elements per tile (exact
    128-bit vectorized BF16 load/store and 64-bit FP8 store), keeping all 3
    tiles in registers for a single HBM pass, one CTA RMS reduction, and
    intra-tile per-group absmax + FP8 quantization.
    """
    row = tl.program_id(0).to(tl.int64)
    sx = tl.multiple_of(stride_x, 8).to(tl.int64)
    sr = tl.multiple_of(stride_r, 8).to(tl.int64)
    sq = tl.multiple_of(stride_q, 16).to(tl.int64)
    ss_col = tl.multiple_of(stride_s_col, 4).to(tl.int64)

    x_row = x_ptr + row * sx
    r_row = r_ptr + row * sr
    q_row = q_ptr + row * sq
    if WRITE_BF16:
        sy = tl.multiple_of(stride_y, 8).to(tl.int64)
        y_row = y_ptr + row * sy

    c0 = tl.arange(0, TILE)
    c1 = c0 + TILE
    c2 = c0 + 2 * TILE

    r0 = (tl.load(x_row + c0).to(tl.float32) + tl.load(r_row + c0).to(tl.float32)).to(
        tl.bfloat16
    )
    r1 = (tl.load(x_row + c1).to(tl.float32) + tl.load(r_row + c1).to(tl.float32)).to(
        tl.bfloat16
    )
    r2 = (tl.load(x_row + c2).to(tl.float32) + tl.load(r_row + c2).to(tl.float32)).to(
        tl.bfloat16
    )

    tl.store(r_row + c0, r0)
    tl.store(r_row + c1, r1)
    tl.store(r_row + c2, r2)

    s0 = r0.to(tl.float32)
    s1 = r1.to(tl.float32)
    s2 = r2.to(tl.float32)

    inv_n: tl.constexpr = 1.0 / (3 * TILE)
    var = tl.sum(s0 * s0 + s1 * s1 + s2 * s2, axis=0) * inv_n
    rstd = tl.rsqrt(var + eps)

    NUM_GROUPS_PER_TILE: tl.constexpr = TILE // GROUP_SIZE
    g0 = tl.arange(0, NUM_GROUPS_PER_TILE)
    g1 = g0 + NUM_GROUPS_PER_TILE
    g2 = g0 + 2 * NUM_GROUPS_PER_TILE

    # Tile 0
    w0 = tl.load(w_ptr + c0).to(tl.float32)
    y0_bf16 = (s0 * rstd * w0).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(y_row + c0, y0_bf16)
    y0_grp = tl.reshape(y0_bf16.to(tl.float32), (NUM_GROUPS_PER_TILE, GROUP_SIZE))
    amax0 = tl.maximum(tl.max(tl.abs(y0_grp), axis=1), scale_eps)
    scale0 = amax0 * inv_fp8_max
    q_scale0 = fp8_max / amax0
    q0 = tl.clamp(y0_grp * q_scale0[:, None], -fp8_max, fp8_max).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_row + c0, tl.reshape(q0, (TILE,)))
    tl.store(s_ptr + g0.to(tl.int64) * ss_col + row, scale0)

    # Tile 1
    w1 = tl.load(w_ptr + c1).to(tl.float32)
    y1_bf16 = (s1 * rstd * w1).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(y_row + c1, y1_bf16)
    y1_grp = tl.reshape(y1_bf16.to(tl.float32), (NUM_GROUPS_PER_TILE, GROUP_SIZE))
    amax1 = tl.maximum(tl.max(tl.abs(y1_grp), axis=1), scale_eps)
    scale1 = amax1 * inv_fp8_max
    q_scale1 = fp8_max / amax1
    q1 = tl.clamp(y1_grp * q_scale1[:, None], -fp8_max, fp8_max).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_row + c1, tl.reshape(q1, (TILE,)))
    tl.store(s_ptr + g1.to(tl.int64) * ss_col + row, scale1)

    # Tile 2
    w2 = tl.load(w_ptr + c2).to(tl.float32)
    y2_bf16 = (s2 * rstd * w2).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(y_row + c2, y2_bf16)
    y2_grp = tl.reshape(y2_bf16.to(tl.float32), (NUM_GROUPS_PER_TILE, GROUP_SIZE))
    amax2 = tl.maximum(tl.max(tl.abs(y2_grp), axis=1), scale_eps)
    scale2 = amax2 * inv_fp8_max
    q_scale2 = fp8_max / amax2
    q2 = tl.clamp(y2_grp * q_scale2[:, None], -fp8_max, fp8_max).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_row + c2, tl.reshape(q2, (TILE,)))
    tl.store(s_ptr + g2.to(tl.int64) * ss_col + row, scale2)


@triton.jit
def _fused_add_rmsnorm_fp8_quant_oop_1pass_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    s_ptr,
    stride_x,
    stride_r,
    stride_y,
    stride_q,
    stride_s_col,
    eps,
    fp8_max,
    inv_fp8_max,
    scale_eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    WRITE_BF16: tl.constexpr,
):
    """General 1-pass out-of-place fused add + RMSNorm + group FP8 quant for
    ``N <= 8192`` and ``N % GROUP_SIZE == 0``."""
    row = tl.program_id(0).to(tl.int64)
    sx = tl.multiple_of(stride_x, 8).to(tl.int64)
    sr = tl.multiple_of(stride_r, 8).to(tl.int64)
    sq = tl.multiple_of(stride_q, 16).to(tl.int64)
    ss_col = tl.multiple_of(stride_s_col, 4).to(tl.int64)

    x_row = x_ptr + row * sx
    r_row = r_ptr + row * sr
    q_row = q_ptr + row * sq
    if WRITE_BF16:
        sy = tl.multiple_of(stride_y, 8).to(tl.int64)
        y_row = y_ptr + row * sy

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_row + cols, mask=mask, other=0.0).to(tl.float32)
    r_new = (x + r).to(tl.bfloat16)
    tl.store(r_row + cols, r_new, mask=mask)

    s = tl.where(mask, r_new.to(tl.float32), 0.0)
    inv_n: tl.constexpr = 1.0 / N
    var = tl.sum(s * s, axis=0) * inv_n
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_bf16 = (s * rstd * w).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(y_row + cols, y_bf16, mask=mask)

    NUM_GROUPS_BLOCK: tl.constexpr = BLOCK_N // GROUP_SIZE
    NUM_GROUPS: tl.constexpr = N // GROUP_SIZE
    y_clean = tl.where(mask, y_bf16.to(tl.float32), 0.0)
    y_grp = tl.reshape(y_clean, (NUM_GROUPS_BLOCK, GROUP_SIZE))
    amax = tl.maximum(tl.max(tl.abs(y_grp), axis=1), scale_eps)
    scale = amax * inv_fp8_max
    q_scale = fp8_max / amax
    q = tl.clamp(y_grp * q_scale[:, None], -fp8_max, fp8_max).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_row + cols, tl.reshape(q, (BLOCK_N,)), mask=mask)

    g = tl.arange(0, NUM_GROUPS_BLOCK)
    g_mask = g < NUM_GROUPS
    tl.store(s_ptr + g.to(tl.int64) * ss_col + row, scale, mask=g_mask)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _eager_fallback(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    write_bf16: bool,
    group_size: int,
    fp8_max: float,
    scale_eps: float,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x.shape
    res_rounded = (x.to(torch.float32) + residual.to(torch.float32)).to(residual.dtype)
    residual.copy_(res_rounded)
    s = res_rounded.to(torch.float32)
    rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_bf16 = (s * rstd * weight.to(torch.float32)).to(torch.bfloat16)

    num_groups = N // group_size
    y_grp = y_bf16.to(torch.float32).view(M, num_groups, group_size)
    amax = torch.clamp(y_grp.abs().amax(dim=-1), min=scale_eps)
    scale = amax * (1.0 / fp8_max)
    q_scale = fp8_max / amax
    q_fp8 = (
        torch.clamp(y_grp * q_scale.unsqueeze(-1), -fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
        .view(M, N)
        .contiguous()
    )

    aligned_m = (M + 3) // 4 * 4
    y_scale_col = torch.empty(
        (num_groups, aligned_m), device=x.device, dtype=torch.float32
    )
    y_scale = y_scale_col.transpose(-1, -2)[:M, :]
    y_scale.copy_(scale)
    return (y_bf16 if write_bf16 else None), residual, q_fp8, y_scale


def _eager_rmsnorm_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    write_bf16: bool,
    group_size: int,
    fp8_max: float,
    scale_eps: float,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    M, N = x.shape
    s = x.to(torch.float32)
    rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_bf16 = (s * rstd * weight.to(torch.float32)).to(torch.bfloat16)

    num_groups = N // group_size
    y_grp = y_bf16.to(torch.float32).view(M, num_groups, group_size)
    amax = torch.clamp(y_grp.abs().amax(dim=-1), min=scale_eps)
    scale = amax * (1.0 / fp8_max)
    q_scale = fp8_max / amax
    q_fp8 = (
        torch.clamp(y_grp * q_scale.unsqueeze(-1), -fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
        .view(M, N)
        .contiguous()
    )

    aligned_m = (M + 3) // 4 * 4
    y_scale_col = torch.empty(
        (num_groups, aligned_m), device=x.device, dtype=torch.float32
    )
    y_scale = y_scale_col.transpose(-1, -2)[:M, :]
    y_scale.copy_(scale)
    return (y_bf16 if write_bf16 else None), q_fp8, y_scale


def fast_bf16_rmsnorm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    write_bf16: bool = True,
    group_size: int = 128,
    fp8_max: float = 448.0,
    scale_eps: float = 1e-10,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Fused SM90 CUDA JIT RMSNorm + optional BF16 output + per-token group-128
    FP8 E4M3 quantization (no residual add).

    Used on DSpark capture boundaries after pull all-reduce has already updated
    and broadcast the post-add residual stream.

    Returns:
        ``(y_bf16_or_None, y_fp8, y_scale)``
    """
    N = x.shape[-1]
    assert N % group_size == 0, f"N={N} must be divisible by group_size={group_size}"

    if x.numel() == 0:
        M = x.shape[0]
        y_bf16 = (
            torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            if write_bf16
            else None
        )
        y_fp8 = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
        y_scale = torch.empty(
            (N // group_size, 0), dtype=torch.float32, device=x.device
        ).transpose(-1, -2)
        return y_bf16, y_fp8, y_scale

    if (
        x.is_cuda
        and weight.is_cuda
        and x.ndim == 2
        and weight.ndim == 1
        and weight.shape[0] == N
        and x.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and group_size == 128
        and fp8_max == 448.0
        and 512 <= N <= 16384
        and N % 512 == 0
        and _is_sm90_cuda_jit_supported()
    ):
        if write_bf16:
            y_bf16, y_fp8, y_scale = _cuda_rmsnorm_fp8_quant_bf16_op(
                x, weight, float(eps), float(scale_eps)
            )
            return y_bf16, y_fp8, y_scale
        y_fp8, y_scale = _cuda_rmsnorm_fp8_quant_only_op(
            x, weight, float(eps), float(scale_eps)
        )
        return None, y_fp8, y_scale

    return _eager_rmsnorm_fallback(
        x, weight, eps, write_bf16, group_size, fp8_max, scale_eps
    )


def fast_bf16_add_rmsnorm_fp8_quant_oop(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    write_bf16: bool = True,
    group_size: int = 128,
    fp8_max: float = 448.0,
    scale_eps: float = 1e-10,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Out-of-place fused residual add + RMSNorm + per-token group FP8 quant.

    Mutates ``residual`` in-place (``residual = BF16(x + residual)``), never
    writes to ``x``, optionally writes ``y_bf16``, and emits ``(y_fp8, y_scale)``
    where ``y_scale`` is DeepGEMM-compatible column-major TMA-aligned FP32 of
    shape ``(M, N // group_size)`` with stride ``(1, ceil_align(M, 4))``.

    Returns:
        ``(y_bf16_or_None, residual, y_fp8, y_scale)``
    """
    N = x.shape[-1]
    assert N % group_size == 0, f"N={N} must be divisible by group_size={group_size}"

    if x.numel() == 0:
        M = x.shape[0]
        y_bf16 = (
            torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            if write_bf16
            else None
        )
        y_fp8 = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
        y_scale = torch.empty(
            (N // group_size, 0), dtype=torch.float32, device=x.device
        ).transpose(-1, -2)
        return y_bf16, residual, y_fp8, y_scale

    if (
        not x.is_cuda
        or not residual.is_cuda
        or not weight.is_cuda
        or x.ndim != 2
        or residual.ndim != 2
        or weight.ndim != 1
        or x.shape != residual.shape
        or weight.shape[0] != N
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or not _is_power_of_two(group_size)
        or group_size < 16
        or N > 8192
        or residual.stride(1) != 1
        or residual.stride(0) % 8 != 0
    ):
        return _eager_fallback(
            x, residual, weight, eps, write_bf16, group_size, fp8_max, scale_eps
        )

    x_2d = x
    if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 != 0:
        x_2d = x_2d.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    M = x_2d.shape[0]
    num_groups = N // group_size
    aligned_m = (M + 3) // 4 * 4

    y_bf16 = (
        torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        if write_bf16
        else None
    )
    y_fp8 = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale_col = torch.empty(
        (num_groups, aligned_m), dtype=torch.float32, device=x.device
    )
    y_scale = y_scale_col.transpose(-1, -2)[:M, :]

    # Dummy pointer when WRITE_BF16=False (never dereferenced by the kernel).
    y_ptr_arg = y_bf16 if write_bf16 else x_2d
    stride_y = y_bf16.stride(0) if write_bf16 else 0

    inv_fp8_max = 1.0 / float(fp8_max)

    if (
        N % 3 == 0
        and _is_power_of_two(N // 3)
        and 512 <= (N // 3) <= 2048
        and (N // 3) % group_size == 0
    ):
        tile = N // 3
        num_warps = 8 if tile >= 2048 else 4
        _fused_add_rmsnorm_fp8_quant_oop_3tile_kernel[(M,)](
            x_2d,
            residual,
            weight,
            y_ptr_arg,
            y_fp8,
            y_scale_col,
            x_2d.stride(0),
            residual.stride(0),
            stride_y,
            y_fp8.stride(0),
            aligned_m,
            float(eps),
            float(fp8_max),
            inv_fp8_max,
            float(scale_eps),
            TILE=tile,
            GROUP_SIZE=group_size,
            WRITE_BF16=write_bf16,
            num_warps=num_warps,
        )
    else:
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
        _fused_add_rmsnorm_fp8_quant_oop_1pass_kernel[(M,)](
            x_2d,
            residual,
            weight,
            y_ptr_arg,
            y_fp8,
            y_scale_col,
            x_2d.stride(0),
            residual.stride(0),
            stride_y,
            y_fp8.stride(0),
            aligned_m,
            float(eps),
            float(fp8_max),
            inv_fp8_max,
            float(scale_eps),
            N=N,
            BLOCK_N=block_n,
            GROUP_SIZE=group_size,
            WRITE_BF16=write_bf16,
            num_warps=num_warps,
        )

    return y_bf16, residual, y_fp8, y_scale
