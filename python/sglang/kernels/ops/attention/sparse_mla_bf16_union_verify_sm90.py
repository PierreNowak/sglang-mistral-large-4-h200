# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""JIT-compiled SM90 BF16-KV G=4 Union-Packed Sparse MLA Verify Attention Kernel.

Targets speculative target-verify (next_n=4, H=8 local heads, d_v=512,
d_qk in {512, 576}, paged BF16 KV cache) on NVIDIA Hopper (SM90 / H200).

Three CUDA kernels live in ``kernels/jit/csrc/sparse_mla_bf16_union_verify_sm90/``:
  1. ``dsa_union_dedup_verify_g4``: 1-pass page-bucketed SMEM open-addressed hash
     dedup over 4 draft tokens per request (80 KiB SMEM, up to 8,192 distinct slots).
  2. ``sparse_mla_bf16_union_verify_sm90<D_QK>``: 3-warpgroup SM90 BF16 split-K
     attention with 4-stage SW128 K ring buffer, zero V-transpose (reuses K.nope
     directly via Layout_MN_SW128_Atom), fused BF16 Q prologue, and native NoPE
     D_QK=512 dispatch.
  3. ``sparse_mla_verify_splitk_combine``: L2-resident FP32 log-sum-exp combine
     writing vectorized BF16 output ``[BS * 4, 8, 512]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

VERIFY_G = 4
VERIFY_HEADS = 8
VERIFY_D_V = 512
VERIFY_MAX_TOPK = 2048  # 4 * 2048 = 8192 <= 16384 / 2 (50% max load factor)


def _bf16_verify_cuda_flags() -> list[str]:
    return [
        "-O3",
        "-DNDEBUG",
        "-DCUTE_USE_PACKED_TUPLE=1",
        "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
        "--use_fast_math",
    ]


@cache_once
def _jit_sparse_mla_bf16_union_verify_module() -> Module:
    return load_jit(
        "sparse_mla_bf16_union_verify_sm90",
        cuda_files=[
            "sparse_mla_bf16_union_verify_sm90/entry.cuh",
        ],
        cuda_wrappers=[
            ("dedup", "sparse_mla_bf16_union_verify_dedup"),
            ("fwd", "sparse_mla_bf16_union_verify_fwd"),
            ("combine", "sparse_mla_bf16_union_verify_combine"),
        ],
        extra_cuda_cflags=_bf16_verify_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


_resolved_entries: Optional[tuple] = None
_EMPTY_Q_ROPES: dict[torch.device, torch.Tensor] = {}


def _get_entries() -> tuple:
    global _resolved_entries
    if _resolved_entries is None:
        m = _jit_sparse_mla_bf16_union_verify_module()
        _resolved_entries = (m["dedup"], m["fwd"], m["combine"])
    return _resolved_entries


def _get_empty_q_rope(device: torch.device) -> torch.Tensor:
    empty = _EMPTY_Q_ROPES.get(device)
    if empty is None:
        empty = torch.empty((0, VERIFY_HEADS, 0), dtype=torch.bfloat16, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _EMPTY_Q_ROPES[device] = empty
    return empty


def _is_aligned_bf16_3d(t: torch.Tensor) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.ndim == 3
        and t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and (t.shape[0] <= 1 or ((t.stride(0) * 2) & 15) == 0)
        and (t.shape[1] <= 1 or ((t.stride(1) * 2) & 15) == 0)
    )


def select_verify_num_splits(
    bs: int,
    target_ctas: int = 128,
    max_splits: int = 32,
) -> int:
    """Choose static split-K factor S targeting ~128 CTAs (0.97 wave on 132-SM H200)."""
    if bs <= 0:
        return 1
    return max(1, min(max_splits, target_ctas // bs))


# ---------------------------------------------------------------------------
# Registered custom ops (CUDA-graph & torch.compile safe)
# ---------------------------------------------------------------------------


@register_custom_op(
    op_name="sparse_mla_bf16_union_verify_dedup",
    mutates_args=["uidx", "ubits", "ulen"],
)
def _sparse_mla_bf16_union_verify_dedup_op(
    indices: torch.Tensor,
    uidx: torch.Tensor,
    ubits: torch.Tensor,
    ulen: torch.Tensor,
) -> None:
    dedup_fn, _, _ = _get_entries()
    dedup_fn(indices, uidx, ubits, ulen)


@register_custom_op(
    op_name="sparse_mla_bf16_union_verify_fwd",
    mutates_args=["o_partial", "lse_partial"],
)
def _sparse_mla_bf16_union_verify_fwd_op(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    uidx: torch.Tensor,
    ubits: torch.Tensor,
    ulen: torch.Tensor,
    o_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    sm_scale: float,
) -> None:
    _, fwd_fn, _ = _get_entries()
    fwd_fn(q_nope, q_rope, kv, uidx, ubits, ulen, o_partial, lse_partial, sm_scale)


@register_custom_op(
    op_name="sparse_mla_bf16_union_verify_combine",
    mutates_args=["out"],
)
def _sparse_mla_bf16_union_verify_combine_op(
    o_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _, _, combine_fn = _get_entries()
    combine_fn(o_partial, lse_partial, out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@debug_kernel_api
def dsa_union_dedup_verify_g4(
    indices: torch.Tensor,
    *,
    uidx: Optional[torch.Tensor] = None,
    ubits: Optional[torch.Tensor] = None,
    ulen: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Page-bucketed SMEM hash union-dedup for G=4 verify physical KV slot IDs.

    Args:
        indices: ``[BS * 4, K]`` int32 physical KV slot IDs (``-1`` sentinel for OOB).
        uidx: optional pre-allocated ``[BS, 4 * K]`` int32 buffer.
        ubits: optional pre-allocated ``[BS, 4 * K]`` uint8 buffer.
        ulen: optional pre-allocated ``[BS]`` int32 buffer.

    Returns:
        ``(uidx, ubits, ulen)`` with zero GPU->CPU synchronization.
    """
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError(
            f"indices must be 2D int32 [BS*4, K], got {tuple(indices.shape)} {indices.dtype}"
        )
    if not indices.is_contiguous():
        indices = indices.contiguous()
    t_rows, k = indices.shape
    if t_rows % VERIFY_G != 0:
        raise ValueError(f"indices rows ({t_rows}) must be a multiple of {VERIFY_G}")
    if k <= 0 or k > VERIFY_MAX_TOPK:
        raise ValueError(f"K ({k}) must be in [1, {VERIFY_MAX_TOPK}]")

    bs = t_rows // VERIFY_G
    gk = VERIFY_G * k
    device = indices.device

    if uidx is None:
        uidx = torch.empty((bs, gk), dtype=torch.int32, device=device)
    if ubits is None:
        ubits = torch.empty((bs, gk), dtype=torch.uint8, device=device)
    if ulen is None:
        ulen = torch.empty((bs,), dtype=torch.int32, device=device)

    if bs > 0:
        _sparse_mla_bf16_union_verify_dedup_op(indices, uidx, ubits, ulen)
    return uidx, ubits, ulen


@debug_kernel_api
def sparse_mla_bf16_union_verify_attn_only(
    q_nope: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    kv: torch.Tensor,
    uidx: torch.Tensor,
    ubits: torch.Tensor,
    ulen: torch.Tensor,
    sm_scale: float,
    *,
    num_splits: Optional[int] = None,
    o_partial: Optional[torch.Tensor] = None,
    lse_partial: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Kernel 2 only (SM90 split-K BF16 attention -> FP32 partial outputs)."""
    if q_nope.ndim != 3 or q_nope.shape[1] != VERIFY_HEADS:
        raise ValueError(
            f"q_nope must have shape [BS*4, 8, 512|576], got {tuple(q_nope.shape)}"
        )
    if not _is_aligned_bf16_3d(q_nope):
        q_nope = q_nope.contiguous()
    device = q_nope.device
    if q_rope is None or (q_rope.ndim == 3 and q_rope.shape[2] == 0):
        q_rope_arg = _get_empty_q_rope(device)
    else:
        q_rope_arg = q_rope if _is_aligned_bf16_3d(q_rope) else q_rope.contiguous()

    if kv.ndim == 2:
        kv = kv.unsqueeze(1)
    if not _is_aligned_bf16_3d(kv):
        kv = kv.contiguous()

    bs = uidx.shape[0]
    if o_partial is not None:
        s = o_partial.shape[1]
    elif lse_partial is not None:
        s = lse_partial.shape[1]
    else:
        s = num_splits if num_splits is not None else select_verify_num_splits(bs)
    if num_splits is not None and s != num_splits:
        raise ValueError(
            f"num_splits ({num_splits}) mismatches partial buffer split dim ({s})"
        )
    if o_partial is None:
        o_partial = torch.empty((bs, s, 32, VERIFY_D_V), dtype=torch.float32, device=device)
    if lse_partial is None:
        lse_partial = torch.empty((bs, s, 32), dtype=torch.float32, device=device)

    if bs > 0:
        _sparse_mla_bf16_union_verify_fwd_op(
            q_nope,
            q_rope_arg,
            kv,
            uidx,
            ubits,
            ulen,
            o_partial,
            lse_partial,
            float(sm_scale),
        )
    return o_partial, lse_partial


@debug_kernel_api
def sparse_mla_bf16_union_verify_combine_only(
    o_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Kernel 3 only (L2-resident FP32 split-K combine -> BF16 [BS*4, 8, 512])."""
    bs = o_partial.shape[0]
    device = o_partial.device
    if out is None:
        out = torch.empty((bs * VERIFY_G, VERIFY_HEADS, VERIFY_D_V), dtype=torch.bfloat16, device=device)
    if bs > 0:
        _sparse_mla_bf16_union_verify_combine_op(o_partial, lse_partial, out)
    return out


@debug_kernel_api
def sparse_mla_bf16_union_verify_fwd(
    q_nope: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    kv: torch.Tensor,
    uidx: torch.Tensor,
    ubits: torch.Tensor,
    ulen: torch.Tensor,
    sm_scale: float,
    *,
    num_splits: Optional[int] = None,
    o_partial: Optional[torch.Tensor] = None,
    lse_partial: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM90 BF16-KV G=4 union-packed split-K attention + combine.

    Args:
        q_nope: ``[BS * 4, 8, 512]`` (or ``576`` when ``q_rope is None``) BF16.
        q_rope: ``[BS * 4, 8, 64]`` BF16, or ``None`` for NoPE ``D_QK=512`` fast path.
        kv: ``[num_kv_slots, 1, kv_dim]`` BF16 (``kv_dim >= active d_qk``).
        uidx: ``[BS, 4 * K]`` int32 unique physical KV slot IDs from dedup.
        ubits: ``[BS, 4 * K]`` uint8 4-bit ownership mask per KV slot.
        ulen: ``[BS]`` int32 unique count per request.
        sm_scale: softmax attention scale.
        num_splits: optional explicit split-K factor ``S``.
        o_partial: optional pre-allocated ``[BS, S, 32, 512]`` FP32 buffer.
        lse_partial: optional pre-allocated ``[BS, S, 32]`` FP32 buffer.
        out: optional pre-allocated ``[BS * 4, 8, 512]`` BF16 output buffer.

    Returns:
        ``out`` tensor of shape ``[BS * 4, 8, 512]`` in BF16.
    """
    o_partial, lse_partial = sparse_mla_bf16_union_verify_attn_only(
        q_nope=q_nope,
        q_rope=q_rope,
        kv=kv,
        uidx=uidx,
        ubits=ubits,
        ulen=ulen,
        sm_scale=sm_scale,
        num_splits=num_splits,
        o_partial=o_partial,
        lse_partial=lse_partial,
    )
    return sparse_mla_bf16_union_verify_combine_only(
        o_partial=o_partial,
        lse_partial=lse_partial,
        out=out,
    )
