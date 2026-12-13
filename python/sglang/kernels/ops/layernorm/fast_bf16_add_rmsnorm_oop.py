# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Vectorized 128-bit-aligned out-of-place BF16 fused_add_rmsnorm in Triton.

Updates ``residual`` in-place (``residual = BF16(x + residual)``) and writes
``rmsnorm(residual) * weight`` into a freshly allocated output tensor without
overwriting ``x``. Used when CARv2 zero-copy ``mc_out`` is active for both
``o_proj`` and MoE so ``post_attention_layernorm`` releases ``ca_comm``'s pull
workspace before entering MoE.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_oop_3tile_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_r,
    stride_y,
    eps,
    TILE: tl.constexpr,
):
    """Unmasked 1-pass 3-tile fused add + RMSNorm for N == 3 * TILE (e.g. 6144 = 3 * 2048).

    Each thread owns TILE / (num_warps * 32) = 8 BF16 elements per tile (exact
    128-bit vectorized load/store), keeping all 3 tiles in registers for a
    single HBM pass and one CTA reduction.
    """
    row = tl.program_id(0).to(tl.int64)
    sx = tl.multiple_of(stride_x, 8).to(tl.int64)
    sr = tl.multiple_of(stride_r, 8).to(tl.int64)
    sy = tl.multiple_of(stride_y, 8).to(tl.int64)
    x_row = x_ptr + row * sx
    r_row = r_ptr + row * sr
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

    w0 = tl.load(w_ptr + c0).to(tl.float32)
    tl.store(y_row + c0, (s0 * rstd * w0).to(tl.bfloat16))

    w1 = tl.load(w_ptr + c1).to(tl.float32)
    tl.store(y_row + c1, (s1 * rstd * w1).to(tl.bfloat16))

    w2 = tl.load(w_ptr + c2).to(tl.float32)
    tl.store(y_row + c2, (s2 * rstd * w2).to(tl.bfloat16))


@triton.jit
def _fused_add_rmsnorm_oop_1pass_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_r,
    stride_y,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """General 1-pass out-of-place fused add + RMSNorm for N <= 8192."""
    row = tl.program_id(0).to(tl.int64)
    sx = tl.multiple_of(stride_x, 8).to(tl.int64)
    sr = tl.multiple_of(stride_r, 8).to(tl.int64)
    sy = tl.multiple_of(stride_y, 8).to(tl.int64)
    x_row = x_ptr + row * sx
    r_row = r_ptr + row * sr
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
    tl.store(y_row + cols, (s * rstd * w).to(tl.bfloat16), mask=mask)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fast_bf16_fused_add_rmsnorm_oop(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place fused residual add + RMSNorm for BF16 activations.

    Mutates ``residual`` in-place (``residual += x``) and returns
    ``(out, residual)`` where ``out`` is a newly allocated tensor that does not
    alias ``x``.
    """
    if x.numel() == 0:
        return torch.empty_like(x), residual

    N = x.shape[-1]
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
        or N > 8192
        or N % 8 != 0
        or residual.stride(1) != 1
        or residual.stride(0) % 8 != 0
    ):
        res_rounded = (x.to(torch.float32) + residual.to(torch.float32)).to(
            residual.dtype
        )
        residual.copy_(res_rounded)
        s = res_rounded.to(torch.float32)
        rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (s * rstd * weight.to(torch.float32)).to(x.dtype)
        return y, residual

    x_2d = x
    if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 != 0:
        x_2d = x_2d.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    M = x_2d.shape[0]
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

    if N % 3 == 0 and _is_power_of_two(N // 3) and 512 <= (N // 3) <= 2048:
        tile = N // 3
        num_warps = 8 if tile >= 2048 else 4
        _fused_add_rmsnorm_oop_3tile_kernel[(M,)](
            x_2d,
            residual,
            weight,
            y,
            x_2d.stride(0),
            residual.stride(0),
            y.stride(0),
            float(eps),
            TILE=tile,
            num_warps=num_warps,
        )
    else:
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
        _fused_add_rmsnorm_oop_1pass_kernel[(M,)](
            x_2d,
            residual,
            weight,
            y,
            x_2d.stride(0),
            residual.stride(0),
            y.stride(0),
            float(eps),
            N=N,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

    return y, residual
