# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Fused SM90 CUDA JIT BF16 LayerNorm + per-token group-128 FP8 quantization.

Produces ``(y_fp8, y_scale)`` directly without materializing an intermediate
BF16 tensor, with DeepGEMM TMA-aligned column-major FP32 scales and optional
zero-copy row padding (``pad_to_rows``) in the same kernel launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_layernorm_fp8_group_quant_module(
    hidden_size: int,
    weight_dtype: torch.dtype,
    has_bias: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        weight_dtype,
        has_bias,
        is_arch_support_pdl(),
    )
    return load_jit(
        "layernorm_fp8_group_quant",
        *args,
        cuda_files=["elementwise/rmsnorm_fp8_group_quant.cuh"],
        cuda_wrappers=[
            ("layernorm_fp8_group_quant", f"LayerNormFp8GroupQuantKernel<{args}>::run")
        ],
    )


def _eager_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    pad_to_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    m_out = max(m, pad_to_rows)
    aligned_m = (m_out + 3) // 4 * 4
    num_groups = h // 128

    y_bf16 = F.layer_norm(
        x.float(),
        (h,),
        weight=weight.float(),
        bias=bias.float() if bias is not None else None,
        eps=eps,
    ).to(torch.bfloat16)

    y_grp = y_bf16.float().view(m, num_groups, 128)
    amax = torch.clamp(y_grp.abs().amax(dim=-1), min=1e-10)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    q_active = (
        torch.clamp(y_grp * inv_scale.unsqueeze(-1), -448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(m, h)
    )

    if m_out > m:
        y_fp8 = torch.zeros((m_out, h), dtype=torch.float8_e4m3fn, device=x.device)
        y_fp8[:m].copy_(q_active)
    else:
        y_fp8 = q_active.contiguous()

    y_scale_col = torch.empty(
        (num_groups, aligned_m), dtype=torch.float32, device=x.device
    )
    y_scale = y_scale_col.transpose(-1, -2)[:m_out, :]
    y_scale[:m].copy_(scale)
    if m_out > m:
        y_scale[m:m_out].fill_(1.0)
    return y_fp8, y_scale


def _fast_bf16_layernorm_fp8_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float = 1e-6,
    pad_to_rows: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    m_out = max(m, pad_to_rows)
    aligned_m = (m_out + 3) // 4 * 4
    y_fp8 = torch.empty((m_out, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale = torch.empty(
        (h // 128, aligned_m), dtype=torch.float32, device=x.device
    ).transpose(-1, -2)[:m_out, :]
    return y_fp8, y_scale


@register_custom_op(
    op_name="fast_bf16_layernorm_fp8_quant",
    fake_impl=_fast_bf16_layernorm_fp8_quant_fake,
)
def _fast_bf16_layernorm_fp8_quant_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float = 1e-6,
    pad_to_rows: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    m_out = max(m, int(pad_to_rows))
    aligned_m = (m_out + 3) // 4 * 4
    num_groups = h // 128

    if m_out == 0:
        y_fp8 = torch.empty((0, h), dtype=torch.float8_e4m3fn, device=x.device)
        y_scale = torch.empty(
            (num_groups, 0), dtype=torch.float32, device=x.device
        ).transpose(-1, -2)
        return y_fp8, y_scale

    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.ndim != 1
        or weight.shape[0] != h
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or h < 512
        or h > 16384
        or h % 512 != 0
    ):
        return _eager_fallback(x, weight, bias, eps, m_out)

    x_in = x
    if x_in.stride(1) != 1 or x_in.stride(0) % 8 != 0 or x_in.data_ptr() % 16 != 0:
        x_in = x_in.contiguous()
    w_in = weight if (weight.is_contiguous() and weight.data_ptr() % 16 == 0) else weight.contiguous()
    b_in: Optional[torch.Tensor] = None
    if bias is not None:
        b_in = bias if bias.dtype == w_in.dtype else bias.to(w_in.dtype)
        if not b_in.is_contiguous() or b_in.data_ptr() % 16 != 0:
            b_in = b_in.contiguous()

    y_fp8 = torch.empty((m_out, h), dtype=torch.float8_e4m3fn, device=x.device)
    y_scale_col = torch.empty(
        (num_groups, aligned_m), dtype=torch.float32, device=x.device
    )
    y_scale = y_scale_col.transpose(-1, -2)[:m_out, :]

    module = _jit_layernorm_fp8_group_quant_module(h, w_in.dtype, b_in is not None)
    module.layernorm_fp8_group_quant(x_in, w_in, b_in, y_fp8, y_scale_col, float(eps))
    return y_fp8, y_scale


@debug_kernel_api
def fast_bf16_layernorm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float = 1e-6,
    pad_to_rows: Optional[int] = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 LayerNorm + per-token group-128 FP8 E4M3 quantization.

    Computes LayerNorm in FP32, rounds to BF16 before absmax/FP8 quantization
    (matching standalone ``LayerNorm(bf16) -> per_token_group_quant(bf16)``),
    and returns ``(y_fp8, y_scale)`` where:

    - ``y_fp8`` has shape ``(M_out, H)`` (``M_out = max(M, pad_to_rows or 0)``),
      dtype ``torch.float8_e4m3fn``.
    - ``y_scale`` has shape ``(M_out, H // 128)``, dtype ``torch.float32``,
      with DeepGEMM TMA-aligned column-major stride ``(1, ceil_align(M_out, 4))``.
    - When ``pad_to_rows > M``, padding rows ``[M:M_out]`` are zeroed in
      ``y_fp8`` and filled with ``1.0`` in ``y_scale`` inside the same kernel.
    """
    pad_rows = 0 if pad_to_rows is None else int(pad_to_rows)
    return _fast_bf16_layernorm_fp8_quant_op(x, weight, bias, float(eps), pad_rows)


layernorm_fp8_quant = fast_bf16_layernorm_fp8_quant
