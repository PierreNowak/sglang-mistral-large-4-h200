"""JIT-compiled Q8KV8 sparse prefill attention kernel for SM90 (Hopper/H200).

Uses native FP8 GMMA instructions via CUTLASS/CUTE for MLA attention
with FP8 quantized Q and KV tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    DIM_NOPE,
    DIM_ROPE,
    fp8_dtype,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


# ---------------------------------------------------------------------------
# Build flags
# ---------------------------------------------------------------------------


def _q8kv8_cuda_flags() -> list[str]:
    # Minimal flag set, verified by per-flag ablation on SM90/H200 (CUDA 12.9).
    # The original list was lifted from DeepSeek FlashMLA's AOT setup.py; under
    # this tvm_ffi JIT build only --use_fast_math has any measurable effect, so
    # the rest are dropped.
    #
    # --use_fast_math maps the softmax exp2f to the ex2.approx.f32 MUFU op. Cost
    # of removing it: ~+4.3% at short-context / large-topk (s_kv=8192,
    # topk=2048), ~+1-2% mid, ~0% at long context -- with no accuracy change
    # (its ~2^-22 relative error is far below the fp8-e4m3 quantization noise).
    #
    # Dropped, all confirmed to leave perf and accuracy bit-identical here:
    #   * -U__CUDA_NO_HALF*/__CUDA_NO_BFLOAT16_CONVERSIONS__: these only matter
    #     when the toolchain pre-defines the matching -D__CUDA_NO_* macros, as
    #     torch.utils.cpp_extension's AOT path does (COMMON_NVCC_FLAGS). The JIT
    #     toolchain never defines them, so undefining is a no-op.
    #   * --expt-relaxed-constexpr and -O3: already supplied by the JIT default
    #     target flags (see utils.arch.get_default_target_flags).
    #   * --expt-extended-lambda, -lineinfo, -D_USE_MATH_DEFINES: not required
    #     by this single-translation-unit kernel.
    return [
        "-O3",
        "-DNDEBUG",
        "-DCUTE_USE_PACKED_TUPLE=1",
        "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
        "--use_fast_math",
    ]


# ---------------------------------------------------------------------------
# Module loader
# ---------------------------------------------------------------------------


@cache_once
def _jit_sparse_mla_q8kv8_prefill_module() -> Module:
    return load_jit(
        "sparse_mla_q8kv8_prefill_sm90",
        cuda_files=[
            "sparse_mla_q8kv8_prefill_sm90/entry.cuh",
        ],
        cuda_wrappers=[
            ("dispatch", "sparse_prefill_q8kv8_dispatch"),
            ("dispatch_full", "sparse_prefill_q8kv8_dispatch_full"),
            ("dispatch_topk_length", "sparse_prefill_q8kv8_dispatch_topk_length"),
        ],
        extra_cuda_cflags=_q8kv8_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


@cache_once
def _jit_sparse_mla_q8kv8_prefill_v3_module() -> Module:
    return load_jit(
        "sparse_mla_q8kv8_prefill_sm90_v3",
        cuda_files=[
            "sparse_mla_q8kv8_prefill_sm90/entry_v3.cuh",
        ],
        cuda_wrappers=[
            ("dispatch_union8_v3", "sparse_prefill_q8kv8_v3_dispatch_union8"),
            (
                "dispatch_union8_bf16q_v3",
                "sparse_prefill_q8kv8_v3_dispatch_union8_bf16q",
            ),
        ],
        extra_cuda_cflags=_q8kv8_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


# Pre-resolve entry-point callables on first use to avoid per-call module
# dictionary lookups.
_resolved_entries: Optional[tuple] = None
_resolved_v3_entries: Optional[tuple] = None


def _get_entries() -> tuple:
    global _resolved_entries
    if _resolved_entries is None:
        m = _jit_sparse_mla_q8kv8_prefill_module()
        _resolved_entries = (
            m["dispatch"],
            m["dispatch_full"],
            m["dispatch_topk_length"],
        )
    return _resolved_entries


def _get_v3_entries() -> tuple:
    global _resolved_v3_entries
    if _resolved_v3_entries is None:
        m = _jit_sparse_mla_q8kv8_prefill_v3_module()
        _resolved_v3_entries = (
            m["dispatch_union8_v3"],
            m["dispatch_union8_bf16q_v3"],
        )
    return _resolved_v3_entries


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# Internal custom-op wrappers so the JIT kernel calls participate in
# torch.library / torch.compile tracing and kernel-API debug logging.
# The dispatch_full variant carries the optional attn_sink / topk_length
# tensors as required args; the public API chooses which op to call.
@register_custom_op(
    op_name="sparse_mla_q8kv8_prefill",
    mutates_args=["out", "max_logits", "lse"],
)
def _sparse_mla_q8kv8_prefill_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
) -> None:
    dispatch_fn, _, _ = _get_entries()
    dispatch_fn(
        q,
        kv,
        indices,
        q_scale,
        kv_scale,
        out,
        max_logits,
        lse,
        sm_scale,
    )


@register_custom_op(
    op_name="sparse_mla_q8kv8_prefill_full",
    mutates_args=["out", "max_logits", "lse"],
)
def _sparse_mla_q8kv8_prefill_full_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_length: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
) -> None:
    _, dispatch_full_fn, _ = _get_entries()
    dispatch_full_fn(
        q,
        kv,
        indices,
        q_scale,
        kv_scale,
        attn_sink,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )


@register_custom_op(
    op_name="sparse_mla_q8kv8_prefill_topk_length",
    mutates_args=["out", "max_logits", "lse"],
)
def _sparse_mla_q8kv8_prefill_topk_length_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    topk_length: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
) -> None:
    _, _, dispatch_topk_length_fn = _get_entries()
    dispatch_topk_length_fn(
        q,
        kv,
        indices,
        q_scale,
        kv_scale,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )


@register_custom_op(
    op_name="sparse_mla_q8kv8_prefill_union8_v3",
    mutates_args=["out", "max_logits", "lse"],
)
def _sparse_mla_q8kv8_prefill_union8_v3_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    ubits: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    topk_length: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
) -> None:
    dispatch_union8_v3_fn, _ = _get_v3_entries()
    dispatch_union8_v3_fn(
        q,
        kv,
        indices,
        ubits,
        q_scale,
        kv_scale,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )


@register_custom_op(
    op_name="sparse_mla_q8kv8_prefill_union8_bf16q_v3",
    mutates_args=["out", "max_logits", "lse"],
)
def _sparse_mla_q8kv8_prefill_union8_bf16q_v3_op(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    ubits: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    topk_length: torch.Tensor,
    out: torch.Tensor,
    max_logits: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
) -> None:
    _, dispatch_union8_bf16q_v3_fn = _get_v3_entries()
    dispatch_union8_bf16q_v3_fn(
        q_nope,
        q_rope,
        kv,
        indices,
        ubits,
        q_scale,
        kv_scale,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )


@debug_kernel_api
def sparse_mla_q8kv8_prefill_fwd(
    q: torch.Tensor,  # [s_q, h_q, d_qk], float8_e4m3fn
    kv: torch.Tensor,  # [s_kv, h_kv, d_qk], float8_e4m3fn
    indices: torch.Tensor,  # [s_q, h_kv, topk], int32
    sm_scale: float,
    q_scale: torch.Tensor,  # scalar tensor on GPU, float32
    kv_scale: torch.Tensor,  # scalar tensor on GPU, float32
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,  # [h_q], float32
    topk_length: Optional[torch.Tensor] = None,  # [s_q], int32
    *,
    out: Optional[torch.Tensor] = None,  # [s_q, h_q, d_v], bfloat16
    max_logits: Optional[torch.Tensor] = None,  # [s_q, h_q], float32
    lse: Optional[torch.Tensor] = None,  # [s_q, h_q], float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Q8KV8 (FP8) sparse prefill attention on SM90.

    The kernel writes into three output tensors. By default fresh tensors
    are allocated and returned; callers that want to reuse buffers may pass
    pre-allocated ``out`` / ``max_logits`` / ``lse`` tensors of the expected
    shape/dtype/device. The three output tensors must not alias each other.

    Returns:
        out:        [s_q, h_q, d_v], bfloat16
        max_logits: [s_q, h_q], float32
        lse:        [s_q, h_q], float32
    """
    # Shapes, dtypes, devices and contiguity are checked by the C++ launcher (entry.cuh).
    s_q, h_q = q.shape[0], q.shape[1]
    device = q.device
    # d_v only sizes a freshly allocated out; the launcher checks a caller's out against 512.
    if d_v != 512:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_fwd only supports d_v=512, got {d_v}"
        )
    if attn_sink is not None and topk_length is None:
        raise ValueError("attn_sink requires topk_length to be provided as well")
    if topk_length is not None:
        topk = indices.shape[-1]
        if torch.any(topk_length < 0).item() or torch.any(topk_length > topk).item():
            raise ValueError(
                f"topk_length values must satisfy 0 <= topk_length <= topk ({topk})"
            )

    if out is None:
        out = torch.empty(s_q, h_q, d_v, dtype=torch.bfloat16, device=device)

    if max_logits is None:
        max_logits = torch.empty(s_q, h_q, dtype=torch.float32, device=device)

    if lse is None:
        lse = torch.empty(s_q, h_q, dtype=torch.float32, device=device)

    # The three output tensors are written independently by the kernel; any
    # aliasing among them would corrupt results, so reject it explicitly.
    out_ptr = out.data_ptr()
    ml_ptr = max_logits.data_ptr()
    lse_ptr = lse.data_ptr()
    if out_ptr == ml_ptr or out_ptr == lse_ptr or ml_ptr == lse_ptr:
        raise ValueError("out, max_logits and lse must not alias each other")

    if attn_sink is not None and topk_length is not None:
        _sparse_mla_q8kv8_prefill_full_op(
            q,
            kv,
            indices,
            q_scale,
            kv_scale,
            attn_sink,
            topk_length,
            out,
            max_logits,
            lse,
            sm_scale,
        )
    elif topk_length is not None:
        _sparse_mla_q8kv8_prefill_topk_length_op(
            q,
            kv,
            indices,
            q_scale,
            kv_scale,
            topk_length,
            out,
            max_logits,
            lse,
            sm_scale,
        )
    else:
        _sparse_mla_q8kv8_prefill_op(
            q,
            kv,
            indices,
            q_scale,
            kv_scale,
            out,
            max_logits,
            lse,
            sm_scale,
        )

    return out, max_logits, lse


def q8kv8_padded_num_heads(num_heads: int) -> int:
    """Return a Q-head count supported by the SM90 Q8KV8 kernel."""
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if num_heads <= 64:
        return 64
    if num_heads <= 128:
        return 128
    raise ValueError(
        "DeepSeek-V4 Q8KV8 sparse prefill supports at most 128 local "
        f"query heads, got {num_heads}"
    )


def cast_q_fp8_for_q8kv8_prefill(
    q: torch.Tensor,
    padded_num_heads: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast DeepSeek-V4 sparse-prefill Q to the Q8KV8 kernel format.

    The incoming Q is the model-produced BF16/FP16 tensor already shaped as
    ``(num_tokens, num_heads, 512)`` after removing the singleton MQA axis.

    The SM90 kernel processes query heads in 64-head blocks. Tensor parallelism
    commonly leaves fewer than 64 local heads, so the active heads are copied
    into a zero-padded 64/128-head FP8 tensor.
    """
    assert q.ndim == 3
    assert q.shape[-1] == DIM_NOPE + DIM_ROPE

    num_tokens, num_heads, head_dim = q.shape
    if padded_num_heads is None:
        padded_num_heads = q8kv8_padded_num_heads(num_heads)

    if padded_num_heads not in (64, 128) or padded_num_heads < num_heads:
        raise ValueError(
            f"invalid padded_num_heads={padded_num_heads} for num_heads={num_heads}"
        )

    expected_shape = (num_tokens, padded_num_heads, head_dim)

    if out is None:
        q_fp8 = torch.zeros(
            expected_shape,
            dtype=fp8_dtype,
            device=q.device,
        )
    else:
        if (
            out.shape != expected_shape
            or out.dtype != fp8_dtype
            or out.device != q.device
        ):
            raise ValueError(
                "Q8KV8 Q output must have shape/dtype/device "
                f"{expected_shape}/{fp8_dtype}/{q.device}, got "
                f"{tuple(out.shape)}/{out.dtype}/{out.device}"
            )
        q_fp8 = out
        if padded_num_heads > num_heads:
            q_fp8[:, num_heads:].zero_()

    q_fp8[:, :num_heads].copy_(q)
    q_scale = torch.ones((), dtype=torch.float32, device=q.device)
    return q_fp8, q_scale


# ---------------------------------------------------------------------------
# Union-8 packed Q8KV8 sparse prefill (G=8 tokens x 8 local heads = 64 = B_H)
# ---------------------------------------------------------------------------

_UNION8_IDENTITY_SCALES: dict[torch.device, torch.Tensor] = {}
_UNION8_EMPTY_Q_ROPES: dict[torch.device, torch.Tensor] = {}


def _get_union8_identity_scale(device: torch.device) -> torch.Tensor:
    scale = _UNION8_IDENTITY_SCALES.get(device)
    if scale is None:
        scale = torch.ones((1,), dtype=torch.float32, device=device)
        _UNION8_IDENTITY_SCALES[device] = scale
    return scale


def _get_union8_empty_q_rope(device: torch.device) -> torch.Tensor:
    empty = _UNION8_EMPTY_Q_ROPES.get(device)
    if empty is None:
        empty = torch.empty((0, 8, 0), dtype=torch.bfloat16, device=device)
        _UNION8_EMPTY_Q_ROPES[device] = empty
    return empty


def _is_aligned_bf16_q(t: torch.Tensor) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and (t.shape[0] <= 1 or ((t.stride(0) * 2) & 15) == 0)
        and (t.shape[1] <= 1 or ((t.stride(1) * 2) & 15) == 0)
    )


def _is_aligned_fp8_kv(kv_3d: torch.Tensor, d_qk: int) -> bool:
    return (
        kv_3d.dtype == fp8_dtype
        and kv_3d.stride(2) == 1
        and (kv_3d.data_ptr() & 15) == 0
        and (kv_3d.shape[0] <= 1 or (kv_3d.stride(0) >= d_qk and (kv_3d.stride(0) & 15) == 0))
    )


@debug_kernel_api
def sparse_mla_q8kv8_prefill_union8_bf16q_v3_fwd(
    q_nope: torch.Tensor,  # [T, 8, 512 or 576], bfloat16 (16B-aligned strides)
    q_rope: Optional[torch.Tensor],  # [T, 8, 64] bfloat16 or None
    kv: torch.Tensor,  # [s_kv, 1, d_qk], float8_e4m3fn (stride(0) >= d_qk, 16B-aligned)
    indices: torch.Tensor,  # [NG, 1, gk], int32
    ubits: torch.Tensor,  # [NG, 1, gk], uint8 or int32
    topk_length: torch.Tensor,  # [NG], int32
    sm_scale: float,
    q_scale: torch.Tensor,  # scalar/[1] float32 on GPU
    kv_scale: torch.Tensor,  # scalar/[1] float32 on GPU
    d_v: int = 512,
    *,
    out: Optional[torch.Tensor] = None,  # [NG, 64, 512], bfloat16
    max_logits: Optional[torch.Tensor] = None,  # [NG, 64], float32
    lse: Optional[torch.Tensor] = None,  # [NG, 64], float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V3 SM90 Q8KV8 union-8 kernel with cooperative WG0+WG1 BF16->FP8 Q prologue."""
    if d_v != 512:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8_bf16q_v3_fwd only supports d_v=512, got {d_v}"
        )
    if q_nope.ndim != 3 or q_nope.shape[1] != 8:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8_bf16q_v3_fwd requires q_nope [T, 8, d_nope], got {tuple(q_nope.shape)}"
        )
    if not _is_aligned_bf16_q(q_nope):
        q_nope = q_nope.contiguous()
    device = q_nope.device
    if q_rope is None:
        q_rope_arg = _get_union8_empty_q_rope(device)
    else:
        q_rope_arg = q_rope if _is_aligned_bf16_q(q_rope) else q_rope.contiguous()

    ng = indices.shape[0]
    if out is None:
        out = torch.empty(ng, 64, d_v, dtype=torch.bfloat16, device=device)
    if max_logits is None:
        max_logits = torch.empty(ng, 64, dtype=torch.float32, device=device)
    if lse is None:
        lse = torch.empty(ng, 64, dtype=torch.float32, device=device)

    out_ptr = out.data_ptr()
    ml_ptr = max_logits.data_ptr()
    lse_ptr = lse.data_ptr()
    if out_ptr == ml_ptr or out_ptr == lse_ptr or ml_ptr == lse_ptr:
        raise ValueError("out, max_logits and lse must not alias each other")

    _sparse_mla_q8kv8_prefill_union8_bf16q_v3_op(
        q_nope,
        q_rope_arg,
        kv,
        indices,
        ubits,
        q_scale,
        kv_scale,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )
    return out, max_logits, lse


@debug_kernel_api
def sparse_mla_q8kv8_prefill_union8_v3_fwd(
    q: torch.Tensor,  # [NG, 64, d_qk], float8_e4m3fn (8 tokens x 8 heads)
    kv: torch.Tensor,  # [s_kv, 1, d_qk], float8_e4m3fn
    indices: torch.Tensor,  # [NG, 1, gk], int32
    ubits: torch.Tensor,  # [NG, 1, gk], uint8 or int32
    topk_length: torch.Tensor,  # [NG], int32
    sm_scale: float,
    q_scale: torch.Tensor,  # scalar/[1] float32 on GPU
    kv_scale: torch.Tensor,  # scalar/[1] float32 on GPU
    d_v: int = 512,
    *,
    out: Optional[torch.Tensor] = None,  # [NG, 64, 512], bfloat16
    max_logits: Optional[torch.Tensor] = None,  # [NG, 64], float32
    lse: Optional[torch.Tensor] = None,  # [NG, 64], float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V3 SM90 Q8KV8 union-8 sparse prefill kernel wrapper (pre-quantized FP8 Q)."""
    if d_v != 512:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8_v3_fwd only supports d_v=512, got {d_v}"
        )
    s_q, h_q = q.shape[0], q.shape[1]
    if h_q != 64:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8_v3_fwd requires packed h_q=64, got {h_q}"
        )
    device = q.device

    if out is None:
        out = torch.empty(s_q, h_q, d_v, dtype=torch.bfloat16, device=device)
    if max_logits is None:
        max_logits = torch.empty(s_q, h_q, dtype=torch.float32, device=device)
    if lse is None:
        lse = torch.empty(s_q, h_q, dtype=torch.float32, device=device)

    out_ptr = out.data_ptr()
    ml_ptr = max_logits.data_ptr()
    lse_ptr = lse.data_ptr()
    if out_ptr == ml_ptr or out_ptr == lse_ptr or ml_ptr == lse_ptr:
        raise ValueError("out, max_logits and lse must not alias each other")

    _sparse_mla_q8kv8_prefill_union8_v3_op(
        q,
        kv,
        indices,
        ubits,
        q_scale,
        kv_scale,
        topk_length,
        out,
        max_logits,
        lse,
        sm_scale,
    )
    return out, max_logits, lse


sparse_mla_q8kv8_prefill_union8_bf16q_fwd = (
    sparse_mla_q8kv8_prefill_union8_bf16q_v3_fwd
)
sparse_mla_q8kv8_prefill_union8_fwd = sparse_mla_q8kv8_prefill_union8_v3_fwd


@debug_kernel_api
def sparse_mla_q8kv8_prefill_union8(
    q: torch.Tensor,  # [T, 8, d_qk], bfloat16 or float8_e4m3fn (or q_nope [T, 8, 512] when q_rope is provided)
    kv: torch.Tensor,  # [s_kv, d_qk] or [s_kv, 1, d_qk], bfloat16 or float8_e4m3fn
    indices: torch.Tensor,  # [T, K] or [T, 1, K], int32
    sm_scale: float,
    d_v: int = 512,
    *,
    q_rope: Optional[torch.Tensor] = None,  # optional [T, 8, 64] bfloat16 for fused BF16 Q prologue
    q_scale: Optional[torch.Tensor] = None,
    kv_scale: Optional[torch.Tensor] = None,
    dedup_cache: Optional[dict] = None,
    out: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    use_fused_q_prologue: bool = True,
    use_bitmask_dedup: bool = True,
    ubits_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """End-to-end SM90 Q8KV8 union-8 sparse MLA prefill for H=8 local heads.

    Quantizes BF16 Q/KV using identity per-tensor scales (1.0, saturating cast
    to ``float8_e4m3fn``, matching stock ``flashmla_sparse_q8``), or consumes
    pre-quantized ``float8_e4m3fn`` tensors directly. Pads tail tokens
    ``T % 8 != 0`` with zero rows so ``cuda_union_dedup(indices, G=8)`` masks
    them cleanly with zero NaN.

    Supports both ``d_qk = 576`` (RoPE layers) and ``d_qk = 512`` (NoPE layers),
    optional fused BF16 ``(q_nope, q_rope)`` WG0 prologue, compact ``uint8``
    ``ubits``, and direct-indexed SMEM bitmask deduplication.
    """
    from sglang.kernels.ops.attention.dsa.cuda_union_dedup import cuda_union_dedup

    if q.ndim != 3:
        raise ValueError(f"Expected 3D q [T, 8, d_qk], got shape {tuple(q.shape)}")
    T, H, d_q_in = q.shape
    if H != 8:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8 requires H=8 local heads, got {H}"
        )
    if q_rope is not None:
        if q_rope.ndim != 3 or q_rope.shape != (T, H, 64):
            raise ValueError(
                f"Expected q_rope {(T, H, 64)}, got shape {tuple(q_rope.shape)}"
            )
        if d_q_in != 512:
            raise ValueError(
                f"When q_rope is provided, q must have last dim 512, got {d_q_in}"
            )
        d_qk = 576
    else:
        d_qk = d_q_in
    if d_qk not in (512, 576):
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8 requires d_qk in (512, 576), got {d_qk}"
        )
    if d_v != 512:
        raise ValueError(
            f"sparse_mla_q8kv8_prefill_union8 only supports d_v=512, got {d_v}"
        )

    if kv.ndim == 2:
        kv_3d = kv.unsqueeze(1)
    elif kv.ndim == 3 and kv.shape[1] == 1:
        kv_3d = kv
    else:
        raise ValueError(
            f"Expected kv [s_kv, d_qk] or [s_kv, 1, d_qk], got shape {tuple(kv.shape)}"
        )

    if indices.ndim == 3:
        if indices.shape[1] != 1:
            raise ValueError(
                f"Expected indices [T, 1, K] or [T, K], got shape {tuple(indices.shape)}"
            )
        idx_2d = indices.squeeze(1)
    elif indices.ndim == 2:
        idx_2d = indices
    else:
        raise ValueError(
            f"Expected indices [T, 1, K] or [T, K], got shape {tuple(indices.shape)}"
        )
    if idx_2d.shape[0] != T:
        raise ValueError(
            f"Expected indices.shape[0] == T ({T}), got {idx_2d.shape[0]}"
        )

    device = q.device
    if T == 0:
        empty_out = (
            out
            if out is not None
            else torch.empty((0, H, d_v), dtype=torch.bfloat16, device=device)
        )
        if return_lse:
            empty_stat = torch.empty((0, H), dtype=torch.float32, device=device)
            return empty_out, empty_stat, empty_stat.clone()
        return empty_out

    if not idx_2d.is_contiguous():
        idx_2d = idx_2d.contiguous()

    G = 8
    NG = (T + G - 1) // G
    T_pad = NG * G

    run_bf16_prologue = (
        q.dtype == torch.bfloat16
        and (q_rope is None or q_rope.dtype == torch.bfloat16)
        and (use_fused_q_prologue or q_rope is not None)
    )

    if not run_bf16_prologue:
        q_src = torch.cat([q, q_rope], dim=-1) if q_rope is not None else q
        # Q -> [NG, 64, d_qk] float8_e4m3fn (zero-pad up to 7 tail tokens)
        if T == T_pad:
            q_fp8 = q_src if q_src.dtype == fp8_dtype else q_src.to(fp8_dtype)
            q_packed = q_fp8.contiguous().view(NG, 64, d_qk)
        else:
            q_pad = torch.empty((T_pad, H, d_qk), dtype=fp8_dtype, device=device)
            q_pad[:T].copy_(q_src)
            q_pad[T:].zero_()
            q_packed = q_pad.view(NG, 64, d_qk)

    # KV -> [s_kv, 1, d_qk] float8_e4m3fn (allow zero-copy 16B-aligned outer stride, e.g. kv[:, :, :512])
    kv_fp8 = kv_3d if kv_3d.dtype == fp8_dtype else kv_3d.to(fp8_dtype)
    if not _is_aligned_fp8_kv(kv_fp8, d_qk):
        kv_fp8 = kv_fp8.contiguous()

    identity_scale = _get_union8_identity_scale(device)
    eff_q_scale = identity_scale if q_scale is None else q_scale
    eff_kv_scale = identity_scale if kv_scale is None else kv_scale

    if ubits_dtype is None:
        ubits_dtype = torch.uint8 if use_bitmask_dedup else torch.int32

    num_kv_tokens = kv_fp8.shape[0]
    # 1-pass SMEM bitmask or hash-table union-8 dedup with optional shared-indexer cache
    uidx = ubits = ulen = None
    cache_key = None
    if dedup_cache is not None:
        cache_key = (
            idx_2d.data_ptr(),
            tuple(idx_2d.shape),
            tuple(idx_2d.stride()),
            G,
            num_kv_tokens if use_bitmask_dedup else None,
            ubits_dtype,
        )
        cached = dedup_cache.get(cache_key)
        if cached is not None:
            _, uidx, ubits, ulen = cached
    if uidx is None:
        if dedup_cache is not None:
            dedup_cache.clear()
        uidx, ubits, ulen = cuda_union_dedup(
            idx_2d,
            G,
            num_kv_tokens=num_kv_tokens,
            ubits_dtype=ubits_dtype,
            use_bitmask=use_bitmask_dedup,
        )
        if dedup_cache is not None:
            dedup_cache[cache_key] = (idx_2d, uidx, ubits, ulen)

    # Output buffer: write directly into caller's `out` when T % 8 == 0 and contiguous
    direct_out = out is not None and T == T_pad and out.is_contiguous()
    if out is not None:
        if (
            tuple(out.shape) != (T, H, d_v)
            or out.dtype != torch.bfloat16
            or out.device != device
        ):
            raise ValueError(
                f"Expected out {(T, H, d_v)}/bfloat16/{device}, got "
                f"{tuple(out.shape)}/{out.dtype}/{out.device}"
            )
    out_packed = (
        out.view(NG, 64, d_v)
        if direct_out
        else torch.empty((NG, 64, d_v), dtype=torch.bfloat16, device=device)
    )

    if run_bf16_prologue:
        out_packed, max_logits_packed, lse_packed = (
            sparse_mla_q8kv8_prefill_union8_bf16q_v3_fwd(
                q_nope=q,
                q_rope=q_rope,
                kv=kv_fp8,
                indices=uidx.unsqueeze(1),
                ubits=ubits.unsqueeze(1),
                topk_length=ulen,
                sm_scale=sm_scale,
                q_scale=eff_q_scale,
                kv_scale=eff_kv_scale,
                d_v=d_v,
                out=out_packed,
            )
        )
    else:
        out_packed, max_logits_packed, lse_packed = (
            sparse_mla_q8kv8_prefill_union8_v3_fwd(
                q=q_packed,
                kv=kv_fp8,
                indices=uidx.unsqueeze(1),
                ubits=ubits.unsqueeze(1),
                topk_length=ulen,
                sm_scale=sm_scale,
                q_scale=eff_q_scale,
                kv_scale=eff_kv_scale,
                d_v=d_v,
                out=out_packed,
            )
        )

    out_unpacked = out_packed.view(T_pad, H, d_v)[:T]
    if out is not None and not direct_out:
        out.copy_(out_unpacked)
        out_ret = out
    else:
        out_ret = out_unpacked

    if return_lse:
        return (
            out_ret,
            max_logits_packed.view(T_pad, H)[:T],
            lse_packed.view(T_pad, H)[:T],
        )
    return out_ret
