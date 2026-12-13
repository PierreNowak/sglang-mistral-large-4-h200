# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import logging
from typing import Optional, Tuple, Union

import torch

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.environ import envs
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_nvidia_cublas_version_ge_12_9,
    is_sail,
    is_xpu,
)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_mlu = is_mlu()
_is_npu = is_npu()
_is_musa = is_musa()
_is_sail = is_sail()
_is_fp8_fnuz = is_fp8_fnuz()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_is_gfx95_supported = is_gfx95_supported()
# gfx1250 reuses the gfx95 (CDNA4) code paths for MXFP4 q/k-norm kernels, but it
# runs sglang's rope modules, which lack the separate cos_cache/sin_cache buffers
# the gfx95 fused-rope decode path expects. This flag lets gfx1250 carve out of
# that fused-rope path.
_is_gfx1250_supported = is_gfx1250_supported()

_is_cublas_ge_129 = is_nvidia_cublas_version_ge_12_9()

logger = logging.getLogger(__name__)

NVFP4_CKPT_FP8_ATTN_QUANT_MODULES = ["q_b_proj"]

FORWARD_ABSORB_CORE_ATTENTION_BACKENDS = [
    "fa3",
    "fa4",
    "dsa",
    "flashinfer",
    "trtllm_mla",
    "cutedsl_mla",
    "ascend",
    "intel_xpu",
]
if _is_sail:
    # SailFlashMLABackend takes the absorbed q/k split into nope and rope parts.
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS.append("flashmla")


def _is_block_scale_fp8(proj: torch.nn.Module) -> bool:
    """Return True if proj uses block-scale fp8 quantization.

    Per-channel fp8 has weight_scale shape [N, 1] (one scale per output row).
    Block-scale fp8 has weight_scale shape [N, K/block_size] (multiple columns);
    Fp8LinearMethod stores it as an fp32 weight_scale_inv instead, and only its
    [128, 128] blocks match the fused kernels' 128-wide activation groups.
    The fused gfx95 kernels (fused_rms_fp8_group_quant, fused_flatten_fp8_group_quant)
    are only compatible with block-scale layouts — per-channel layers must fall
    through to the plain bf16 path instead.
    """
    if not hasattr(proj, "weight") or proj.weight.dtype != torch.float8_e4m3fn:
        return False
    weight_scale = getattr(proj, "weight_scale_inv", None)
    if weight_scale is not None:
        block_size = getattr(
            getattr(proj, "quant_method", None), "weight_block_size", None
        )
        if weight_scale.dtype != torch.float32 or list(block_size or ()) != [128, 128]:
            return False
    if weight_scale is None:
        weight_scale = getattr(proj, "weight_scale", None)
    if weight_scale is None or weight_scale.dim() != 2:
        return False
    return weight_scale.shape[-1] > 1


def awq_dequantize_func():
    """
    Get the AWQ dequantize function for the current device

    Return:
        - The AWQ dequantize function for the current device.
        - None if the current device is not supported.
    """
    if _is_cuda:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    elif _is_hip:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_triton as awq_dequantize,
        )

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    elif _is_npu:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_decomposition as awq_dequantize,
        )

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    else:
        return None


def enable_nextn_moe_bf16_cast_to_fp8(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    return (
        envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get()
        and quant_config is not None
        and quant_config.get_name() == "modelopt_fp4"
        and get_moe_runner_backend().is_deep_gemm()
    )


def is_wint4afp8_or_wint4a16_config(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    if quant_config is None:
        return False
    if quant_config.get_name() == "w4afp8":
        return True

    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(quant_config, CompressedTensorsConfig):
        return False
    linear_scheme = quant_config.target_scheme_map.get("Linear", {})
    weight_quant = linear_scheme.get("weights")
    input_quant = linear_scheme.get("input_activations")
    return quant_config._is_wint4afp8(
        weight_quant, input_quant
    ) or quant_config._is_wint4abf16(weight_quant, input_quant)


# Formats whose qweight / qzeros / scales put the output dim last
# (AutoRound packs as auto_gptq or auto_awq).
_OUTPUTS_LAST_PACKED_FORMATS = (
    "awq",
    "awq_marlin",
    "moe_wna16",
    "gptq",
    "gptq_marlin",
    "auto-round",
)


def fuse_qkv_a_proj_tensors(
    name: str,
    *,
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    quant_config: Optional[QuantizationConfig] = None,
) -> torch.Tensor:
    """Merge a q_a_proj tensor with its kv_a_proj_with_mqa twin for
    fused_qkv_a_proj_with_mqa; ``weight_shape`` adds the output rows."""
    if q_a.dim() == 0 and kv_a.dim() == 0:
        return q_a
    if name.endswith(".weight_shape"):
        assert q_a.shape == kv_a.shape == (2,) and q_a[1] == kv_a[1], (
            f"{name}: q_a_proj {q_a.tolist()} and kv_a_proj_with_mqa "
            f"{kv_a.tolist()} must share the input size"
        )
        return torch.stack([q_a[0] + kv_a[0], q_a[1]])
    if name.endswith((".weight_g_idx", ".g_idx")):
        if not torch.equal(q_a, kv_a):
            raise ValueError(
                f"{name}: q_a_proj and kv_a_proj_with_mqa use different "
                "activation orders and cannot be fused."
            )
        return q_a
    # AWQ/GPTQ-packed tensors store the output dim last; a projection such a
    # checkpoint leaves unconverted keeps a plain [out, in] weight. Keyed on
    # the format too, since GGUF also names its tensors qweight.
    packed_outputs_last = (
        quant_config is not None
        and quant_config.get_name() in (_OUTPUTS_LAST_PACKED_FORMATS)
        and name.endswith((".qweight", ".qzeros", ".scales"))
    )
    return torch.cat([q_a, kv_a], dim=1 if packed_outputs_last else 0)


def _get_llama_4_scaling(
    original_max_position_embeddings: int, scaling_beta: float, positions: torch.Tensor
) -> torch.Tensor:
    scaling = 1 + scaling_beta * torch.log(
        1 + torch.floor(positions / original_max_position_embeddings)
    )
    return scaling[..., None, None]


def supports_zero_copy_apply_into(linear: torch.nn.Module) -> bool:
    """Return True iff ``linear`` is a ``RowParallelLinear`` whose ``quant_method``
    writes directly into caller-owned ``output_tensor`` without an intermediate copy.

    Cached on ``linear`` after the first post-weight-load check.
    """
    cached = getattr(linear, "_supports_zero_copy_apply_into", None)
    if cached is not None:
        return cached

    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.utils import use_intel_amx_backend

    supported = False
    if isinstance(linear, RowParallelLinear):
        qm = getattr(linear, "quant_method", None)
        if isinstance(qm, UnquantizedLinearMethod):
            supported = True
        elif isinstance(qm, Fp8LinearMethod):
            supported = bool(
                qm.block_quant
                and not qm.use_marlin
                and not qm.use_npu_block_fp8
                and not qm.use_mxfp8
                and not qm.block_fp8_as_mxfp8
                and not use_intel_amx_backend(linear)
                and not getattr(linear, "small_m_w8a16", False)
                and getattr(
                    qm.w8a8_block_fp8_linear, "func", qm.w8a8_block_fp8_linear
                )
                is deepgemm_w8a8_block_fp8_linear_with_fallback
            )
    linear._supports_zero_copy_apply_into = supported
    return supported


def supports_sm90_deepgemm_block128_fp8(linear: torch.nn.Module) -> bool:
    """Return True iff ``linear`` is an SM90 block-128 FP8 linear backed by
    ``deepgemm_w8a8_block_fp8_linear_with_fallback`` with FP32 activation
    scales (non-UE8M0), capable of directly consuming a pre-quantized
    ``(x_fp8, x_scale)`` pair with TMA-aligned column-major FP32 scales.

    Cached on ``linear`` after the first check.
    """
    cached = getattr(linear, "_supports_sm90_deepgemm_block128_fp8", None)
    if cached is not None:
        return cached

    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )
    from sglang.srt.utils import use_intel_amx_backend

    supported = False
    qm = getattr(linear, "quant_method", None)
    weight = getattr(linear, "weight", None)
    if (
        isinstance(qm, Fp8LinearMethod)
        and qm.block_quant
        and not qm.use_marlin
        and not qm.use_npu_block_fp8
        and not qm.use_mxfp8
        and not qm.block_fp8_as_mxfp8
        and not use_intel_amx_backend(linear)
        and not getattr(linear, "small_m_w8a16", False)
        and list(qm.weight_block_size or ()) == [128, 128]
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and not (
            isinstance(qm.quant_config, Fp8Config)
            and qm.quant_config.scale_fmt == "ue8m0"
        )
        and getattr(qm.w8a8_block_fp8_linear, "func", qm.w8a8_block_fp8_linear)
        is deepgemm_w8a8_block_fp8_linear_with_fallback
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.dtype == torch.float8_e4m3fn
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % 128 == 0
    ):
        supported = True
    linear._supports_sm90_deepgemm_block128_fp8 = supported
    return supported


def _maybe_carv2_mc_out_for_row_linear(
    linear: torch.nn.Module,
    x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    min_tokens: int = 1024,
) -> Optional[torch.Tensor]:
    """Return a CARv2 multicast pull-workspace view for ``linear``'s output when
    SM90 comm/norm fusion is enabled and the subsequent TP all-reduce will run
    eager zero-copy multicast 2-shot pull, or ``None`` otherwise."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import (
        get_exec,
        get_forward,
        get_parallel,
        get_platform,
    )

    if (
        not envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.get()
        or not get_platform().is_sm90
        or get_exec().deterministic.enable_deterministic_inference
        or is_batch_invariant_mode_enabled()
    ):
        return None
    if isinstance(x, tuple):
        if (
            len(x) != 2
            or not isinstance(x[0], torch.Tensor)
            or x[0].ndim != 2
            or x[0].dtype != torch.float8_e4m3fn
        ):
            return None
        x_tensor = x[0]
        out_dtype = torch.bfloat16
    else:
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16:
            return None
        x_tensor = x
        out_dtype = x.dtype
    if not _is_cuda or torch.compiler.is_compiling() or x_tensor.shape[0] < min_tokens:
        return None

    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )

    in_bcg = is_in_breakable_cuda_graph()
    if not in_bcg and torch.cuda.is_current_stream_capturing():
        return None

    parallel = get_parallel()
    exec_ctx = get_exec()
    if (
        is_in_tc_piecewise_cuda_graph()
        or get_forward().sp_active
        or is_dp_attention_enabled()
        or parallel.dwdp_size > 1
        or parallel.enable_prefill_cp
        or parallel.attn_cp_size > 1
        or parallel.attn_tp_size != parallel.tp_size
        or get_attn_tp_context().input_scattered
        or exec_ctx.comm.enable_quant_communications
        or exec_ctx.overlap.enable_two_batch_overlap
    ):
        return None

    tp_group = getattr(linear, "tp_group", None)
    if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
        return None
    if not supports_zero_copy_apply_into(linear):
        return None

    ca_comm = getattr(tp_group, "ca_comm", None)
    if ca_comm is None or (not in_bcg and getattr(ca_comm, "_in_capture", False)):
        return None
    mc_fn = getattr(ca_comm, "mc_out", None)
    if mc_fn is None:
        return None
    cand = mc_fn(x_tensor.shape[0], linear.output_size, out_dtype)
    if cand is not None and cand.data_ptr() != x_tensor.data_ptr():
        return cand
    return None
