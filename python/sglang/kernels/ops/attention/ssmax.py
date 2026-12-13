"""Fused SSMax scaling kernel (Triton).

Computes per-token, per-head affine log-position scaling:

    factor[t, h] = log1p(float32(positions[t])) * float32(s[h]) + float32(b[h])
    out[t, h, ...] = x[t, h, ...] * factor[t, h]

Contract:
- Inputs:
  - ``x``: 3D ``[T, H, D]`` (query tensor) or 2D ``[T, H]`` (head gates),
    ``bfloat16`` / ``float16`` / ``float32`` on CUDA (arbitrary strides).
  - ``positions``: 1D ``[T]`` integer or floating-point position IDs on CUDA.
  - ``s``, ``b``: 1D ``[H]`` learned per-head SSMax parameters on CUDA.
- Rounding modes:
  - ``cast_factor_to_input_dtype=True`` matches
    ``x * factor.unsqueeze(-1).to(x.dtype)`` (``MistralLarge4AttentionMLA._apply_ssmax``).
  - ``cast_factor_to_input_dtype=False`` matches
    ``(x.to(torch.float32) * factor).to(x.dtype)`` (``Indexer._apply_ssmax_to_head_gates``).
- Unsupported dtypes/ranks/non-CUDA/``torch.compile`` fall back to the exact
  PyTorch reference expression.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_GRID_X = (1 << 31) - 1


def _ssmax_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    cast_factor_to_input_dtype: bool,
) -> torch.Tensor:
    factor = (
        torch.log1p(positions.to(torch.float32)).unsqueeze(-1) * s.to(torch.float32)
        + b.to(torch.float32)
    )
    if x.ndim == 3:
        factor = factor.unsqueeze(-1)
    if cast_factor_to_input_dtype:
        return x * factor.to(x.dtype)
    return (x.to(torch.float32) * factor).to(x.dtype)


def _is_non_overlapping_inplace_safe(x: torch.Tensor) -> bool:
    if x.is_contiguous():
        return True
    pairs = sorted(
        ((stride, size) for stride, size in zip(x.stride(), x.shape) if size > 1),
        key=lambda p: p[0],
    )
    expected = 1
    for stride, size in pairs:
        if stride < expected:
            return False
        expected = stride * size
    return True


@triton.jit
def _fused_ssmax_3d_kernel(
    x_ptr,
    pos_ptr,
    s_ptr,
    b_ptr,
    out_ptr,
    H,
    D,
    stride_xt,
    stride_xh,
    stride_xd,
    stride_ot,
    stride_oh,
    stride_od,
    stride_pos,
    stride_s,
    stride_b,
    CAST_FACTOR_TO_INPUT_DTYPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_t = pid // H
    pid_h = pid - pid_t * H

    pos_f32 = tl.load(pos_ptr + pid_t * stride_pos).to(tl.float32)
    log_pos = libdevice.log1p(pos_f32)
    s_val = tl.load(s_ptr + pid_h * stride_s).to(tl.float32)
    b_val = tl.load(b_ptr + pid_h * stride_b).to(tl.float32)
    factor_f32 = log_pos * s_val + b_val
    if CAST_FACTOR_TO_INPUT_DTYPE:
        factor = factor_f32.to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        factor = factor_f32

    x_base = x_ptr + pid_t * stride_xt + pid_h * stride_xh
    out_base = out_ptr + pid_t * stride_ot + pid_h * stride_oh
    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        offs_d_i64 = offs_d.to(tl.int64)
        x_val = tl.load(
            x_base + offs_d_i64 * stride_xd, mask=mask, other=0.0
        ).to(tl.float32)
        out_val = (x_val * factor).to(out_ptr.dtype.element_ty)
        tl.store(out_base + offs_d_i64 * stride_od, out_val, mask=mask)


@triton.jit
def _fused_ssmax_2d_kernel(
    x_ptr,
    pos_ptr,
    s_ptr,
    b_ptr,
    out_ptr,
    T,
    H,
    stride_xt,
    stride_xh,
    stride_ot,
    stride_oh,
    stride_pos,
    stride_s,
    stride_b,
    CAST_FACTOR_TO_INPUT_DTYPE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < T

    pos_f32 = tl.load(
        pos_ptr + t_offs * stride_pos, mask=t_mask, other=0
    ).to(tl.float32)
    log_pos = libdevice.log1p(pos_f32)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        s_val = tl.load(s_ptr + h_offs * stride_s, mask=h_mask, other=0.0).to(
            tl.float32
        )
        b_val = tl.load(b_ptr + h_offs * stride_b, mask=h_mask, other=0.0).to(
            tl.float32
        )
        factor_f32 = log_pos[:, None] * s_val[None, :] + b_val[None, :]
        if CAST_FACTOR_TO_INPUT_DTYPE:
            factor = factor_f32.to(x_ptr.dtype.element_ty).to(tl.float32)
        else:
            factor = factor_f32

        mask = t_mask[:, None] & h_mask[None, :]
        x_val = tl.load(
            x_ptr + t_offs[:, None] * stride_xt + h_offs[None, :] * stride_xh,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        out_val = (x_val * factor).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + t_offs[:, None] * stride_ot + h_offs[None, :] * stride_oh,
            out_val,
            mask=mask,
        )


def fused_ssmax(
    x: torch.Tensor,
    positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    in_place: bool = False,
    cast_factor_to_input_dtype: bool = True,
) -> torch.Tensor:
    """Apply SSMax scaling ``log1p(positions) * s + b`` in a single Triton launch."""
    if (
        not x.is_cuda
        or not positions.is_cuda
        or not s.is_cuda
        or not b.is_cuda
        or x.dtype not in _SUPPORTED_DTYPES
        or torch.compiler.is_compiling()
        or x.ndim not in (2, 3)
        or positions.ndim != 1
        or s.ndim != 1
        or b.ndim != 1
        or x.shape[0] != positions.shape[0]
        or x.shape[1] != s.shape[0]
        or x.shape[1] != b.shape[0]
    ):
        return _ssmax_reference(
            x,
            positions,
            s,
            b,
            cast_factor_to_input_dtype=cast_factor_to_input_dtype,
        )

    if x.numel() == 0:
        return x if in_place else torch.empty_like(x)

    if x.ndim == 3:
        T, H, D = x.shape
        total_th = T * H
        if total_th > _MAX_GRID_X:
            return _ssmax_reference(
                x,
                positions,
                s,
                b,
                cast_factor_to_input_dtype=cast_factor_to_input_dtype,
            )
        if in_place and _is_non_overlapping_inplace_safe(x):
            out = x
        else:
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _fused_ssmax_3d_kernel[(total_th,)](
            x,
            positions,
            s,
            b,
            out,
            H,
            D,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            positions.stride(0),
            s.stride(0),
            b.stride(0),
            CAST_FACTOR_TO_INPUT_DTYPE=cast_factor_to_input_dtype,
            BLOCK_D=256,
            num_warps=2,
        )
        return out

    T, H = x.shape
    block_t = 16
    grid_t = triton.cdiv(T, block_t)
    if grid_t > _MAX_GRID_X:
        return _ssmax_reference(
            x,
            positions,
            s,
            b,
            cast_factor_to_input_dtype=cast_factor_to_input_dtype,
        )
    if in_place and _is_non_overlapping_inplace_safe(x):
        out = x
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _fused_ssmax_2d_kernel[(grid_t,)](
        x,
        positions,
        s,
        b,
        out,
        T,
        H,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        positions.stride(0),
        s.stride(0),
        b.stride(0),
        CAST_FACTOR_TO_INPUT_DTYPE=cast_factor_to_input_dtype,
        BLOCK_T=block_t,
        BLOCK_H=64,
        num_warps=4,
    )
    return out
