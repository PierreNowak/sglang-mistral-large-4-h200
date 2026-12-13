"""Mistral Large 4 fused NVLS pull all-reduce + row-sharded residual + RMSNorm/FP8 sites.

Enabled on SM90 TP>1 NVLink-multicast nodes when
``SGLANG_ENABLE_SM90_COMM_NORM_FUSION`` is on (default True).
Borrows CustomAllReduceV2's existing ``pull_buffers`` + ``pull_mc`` (128 MiB) for
partial sums so ``o_proj``, dense ``down_proj``, and XDEC MoE (``mc_out``) write
directly into the pull buffer with zero D2D staging copies, and allocates a single
persistent symmetric output buffer ``symm_out`` (96 MiB at ``max_tokens=8192``) shared
mutually exclusively across all three pull epilogue modes:

- ``site_bf16`` (Option B): multicast BF16 normed hidden states for BF16 consumers
  (KV-provider / indexer-provider attention, MoE layers, final norm).
- ``site_fp8_only`` (Option C): multicast only ``(y_fp8, scales)`` (49.5 MiB vs 96 MiB
  at M=8192) for FP8-only consumers (dense MLP, KV-consumer + skip-topk attention).
- ``site_capture_residual``: multicast full post-add BF16 residual for DSpark
  ``aux_hidden_states`` capture boundaries, followed by local SM90 CUDA
  ``fast_bf16_rmsnorm_fp8_quant``.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import fused_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import PreQuantFp8Pair

logger = logging.getLogger(__name__)

GROUP = 128
_SCALE_ALIGN_BYTES = 1024
_DEFAULT_MIN_TOKENS = 1024
_DEFAULT_MAX_TOKENS = 8192
_DEFAULT_NUM_BLOCKS = 32
_DEFAULT_ROWS_PER_GROUP = 1


def requested() -> bool:
    return bool(envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.get())


def even_shard(num_tokens: int, rank: int, world_size: int) -> Tuple[int, int]:
    """(row0, rows) this rank owns out of ``num_tokens`` under balanced sharding
    (matching ``sglang::host::distributed::pull::even_shard`` in ``launch.cuh``)."""
    base, extra = divmod(num_tokens, world_size)
    row0 = base * rank + min(rank, extra)
    rows = base + (1 if rank < extra else 0)
    return row0, rows


def _tma_aligned_rows(num_tokens: int) -> int:
    return (num_tokens + 3) // 4 * 4


def _ceil_align(nbytes: int, align: int = _SCALE_ALIGN_BYTES) -> int:
    return (nbytes + align - 1) // align * align


def _alloc_symm_bytes(nbytes: int, group_name: str) -> Tuple[torch.Tensor, int]:
    from torch._C._distributed_c10d import _SymmetricMemory

    with torch.inference_mode(False):
        buf = _SymmetricMemory.empty_strided_p2p(
            (nbytes,),
            (1,),
            torch.uint8,
            torch.device("cuda", torch.cuda.current_device()),
            group_name,
        )
    handle = _SymmetricMemory.rendezvous(buf)
    if handle is None or handle.multicast_ptr == 0:
        raise RuntimeError("no NVLink multicast on this TP group")
    buf.zero_()
    return buf, int(handle.multicast_ptr)


class ML4PullArFusion:
    """Buffers and launches for Mistral Large 4 prefill pull-AR fusion on one TP rank."""

    def __init__(
        self,
        *,
        ca_comm,
        group: dist.ProcessGroup,
        group_name: str,
        hidden_size: int,
        eps: float,
        min_tokens: int,
        max_tokens: int,
        num_blocks: int,
        rows_per_group: int,
    ) -> None:
        # Defer accessing `lease.data` / `lease.get_communicator` until first
        # eager forward (`ensure_bound()`) so later modules (e.g. ParallelLMHead,
        # DSpark) can finish registering WorkspaceRequests before finalization.
        lease = ca_comm._lease
        self._ca_comm = ca_comm
        self._lease = lease
        self._group = group
        self._group_name = group_name

        self.world_size = lease.world_size
        self.rank = lease.rank
        self.hidden = int(hidden_size)
        self.eps = float(eps)

        pull_max_bytes = int(getattr(ca_comm, "_max_pull_size", 0))
        pull_cap_tokens = pull_max_bytes // (self.hidden * 2)
        req_max_tokens = int(max_tokens)
        if pull_cap_tokens < req_max_tokens and self.rank == 0:
            logger.warning(
                "ML4 pull all-reduce fusion max_tokens=%d exceeds CARv2 pull "
                "capacity (%d tokens / %.1f MiB); clamping max_tokens to %d. "
                "Set SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=131072 to enable up to %d tokens.",
                req_max_tokens,
                pull_cap_tokens,
                pull_max_bytes / (1024 * 1024),
                pull_cap_tokens,
                req_max_tokens,
            )
        self.max_tokens = min(req_max_tokens, int(pull_cap_tokens))
        self.min_tokens = int(min_tokens)
        if self.max_tokens < self.min_tokens or self.max_tokens <= 0:
            raise RuntimeError(
                f"CARv2 pull buffer ({pull_max_bytes} B) holds at most "
                f"{pull_cap_tokens} tokens < min_tokens={self.min_tokens}"
            )

        self._pull_blocks = int(ca_comm.config.num_pull_blocks)
        self._num_blocks = min(max(1, int(num_blocks)), self._pull_blocks)
        self._rows_per_group = (
            rows_per_group if rows_per_group in (1, 2) else _DEFAULT_ROWS_PER_GROUP
        )

        T, H = self.max_tokens, self.hidden
        bf16_bytes = T * H * 2
        fp8_plus_scales_bytes = (
            _ceil_align(T * H, _SCALE_ALIGN_BYTES)
            + (H // GROUP) * _tma_aligned_rows(T) * 4
        )
        self._symm_bytes = max(bf16_bytes, fp8_plus_scales_bytes)

        self._bound = False
        self._bind_failed = False
        self._pull_buf: Optional[torch.Tensor] = None
        self._pull_mc: int = 0
        self._comm = None
        self._symm_out: Optional[torch.Tensor] = None
        self._symm_out_mc: int = 0
        self._logged_first_forward = False

    @property
    def is_bound(self) -> bool:
        return self._bound

    def ensure_bound(self) -> bool:
        """Lazily bind to CARv2's finalized pull buffers and allocate ``symm_out``
        on the first non-capturing forward pass (after all model modules have
        registered their WorkspaceRequests)."""
        if self._bound:
            return True
        if self._bind_failed or torch.cuda.is_current_stream_capturing():
            return False
        try:
            data = self._lease.data
            if data.pull_buffers is None or not data.pull_mc:
                raise RuntimeError("CARv2 pull_buffers / pull_mc unavailable")
            pull_buf = data.pull_buffers[self.rank]
            actual_cap_tokens = pull_buf.numel() // (self.hidden * 2)
            if actual_cap_tokens < self.max_tokens:
                if self.rank == 0:
                    logger.warning(
                        "CARv2 finalized pull buffer (%d B) holds %d tokens < planned %d; clamping.",
                        pull_buf.numel(),
                        actual_cap_tokens,
                        self.max_tokens,
                    )
                self.max_tokens = int(actual_cap_tokens)
                if self.max_tokens < self.min_tokens or self.max_tokens <= 0:
                    raise RuntimeError(
                        f"CARv2 pull buffer holds {actual_cap_tokens} tokens < min_tokens={self.min_tokens}"
                    )
                T, H = self.max_tokens, self.hidden
                self._symm_bytes = max(
                    T * H * 2,
                    _ceil_align(T * H, _SCALE_ALIGN_BYTES)
                    + (H // GROUP) * _tma_aligned_rows(T) * 4,
                )
            self._pull_buf = pull_buf
            self._pull_mc = int(data.pull_mc)
            self._comm = self._lease.get_communicator(pull_blocks=self._pull_blocks)
            self._symm_out, self._symm_out_mc = _alloc_symm_bytes(
                self._symm_bytes, self._group_name
            )
            torch.cuda.synchronize()
            dist.barrier(self._group)
            self._bound = True
            if self.rank == 0:
                logger.info(
                    "ML4 pull all-reduce fusion bound: tp=%d, tokens=[%d, %d], "
                    "blocks=%d, rows_per_group=%d, symm_out=%.1f MiB (borrows CARv2 pull_buffers)",
                    self.world_size,
                    self.min_tokens,
                    self.max_tokens,
                    self._num_blocks,
                    self._rows_per_group,
                    self._symm_bytes / (1024 * 1024),
                )
            return True
        except Exception as e:
            self._bind_failed = True
            logger.warning("ML4 pull all-reduce fusion disabled on bind: %s", e)
            return False

    @classmethod
    def create(
        cls,
        hidden_size: int,
        eps: float,
    ) -> Optional["ML4PullArFusion"]:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.layers.layer_boundary import is_dense_ffn_fully_dp
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend
        from sglang.srt.runtime_context import (
            get_exec,
            get_lora,
            get_parallel,
            get_platform,
        )
        from sglang.srt.utils import is_hip

        if not requested():
            return None
        if is_hip() or not get_platform().is_sm90:
            logger.debug("ML4 pull all-reduce fusion skipped: requires CUDA SM90")
            return None
        exec_ctx = get_exec()
        if (
            exec_ctx.deterministic.enable_deterministic_inference
            or is_batch_invariant_mode_enabled()
        ):
            logger.debug(
                "ML4 pull all-reduce fusion skipped: deterministic / batch-invariant mode enabled"
            )
            return None
        if hidden_size % 256 != 0 or hidden_size > 8192:
            logger.debug(
                "ML4 pull all-reduce fusion skipped: unsupported hidden_size=%d",
                hidden_size,
            )
            return None

        parallel = get_parallel()
        reasons = [
            why
            for bad, why in (
                (parallel.tp_size <= 1, "tp_size <= 1"),
                (parallel.attn_tp_size != parallel.tp_size, "attn_tp_size != tp_size"),
                (parallel.moe_ep_size != 1, f"moe_ep_size={parallel.moe_ep_size}"),
                (parallel.pp_size != 1, f"pp_size={parallel.pp_size}"),
                (parallel.attn_cp_size != 1, f"attn_cp_size={parallel.attn_cp_size}"),
                (parallel.enable_prefill_cp, "enable_prefill_cp"),
                (parallel.dwdp_size != 1, f"dwdp_size={parallel.dwdp_size}"),
                (is_dp_attention_enabled(), "dp_attention"),
                (is_dense_ffn_fully_dp(), "dense_ffn_fully_dp"),
                (not get_moe_a2a_backend().is_none(), "moe_a2a_backend"),
                (exec_ctx.comm.enable_quant_communications, "quant_communications"),
                (get_lora().enable_lora, "LoRA"),
            )
            if bad
        ]
        if reasons:
            logger.debug("ML4 pull all-reduce fusion skipped: %s", ", ".join(reasons))
            return None

        tp_group = parallel.tp_group
        ca_comm = getattr(tp_group, "ca_comm", None)
        if (
            ca_comm is None
            or getattr(ca_comm, "disabled", True)
            or not getattr(ca_comm, "_has_pull", False)
            or not getattr(ca_comm._lease, "has_multicast", False)
        ):
            logger.debug(
                "ML4 pull all-reduce fusion skipped: CARv2 multicast pull plane unavailable"
            )
            return None

        try:
            return cls(
                ca_comm=ca_comm,
                group=ca_comm._lease.group,
                group_name=tp_group.cpu_group.group_name,
                hidden_size=hidden_size,
                eps=eps,
                min_tokens=_DEFAULT_MIN_TOKENS,
                max_tokens=_DEFAULT_MAX_TOKENS,
                num_blocks=_DEFAULT_NUM_BLOCKS,
                rows_per_group=_DEFAULT_ROWS_PER_GROUP,
            )
        except Exception as e:
            logger.debug("ML4 pull all-reduce fusion skipped: %s", e)
            return None

    def applies(self, num_tokens: int) -> bool:
        if not (self.min_tokens <= num_tokens <= self.max_tokens):
            return False
        return self.ensure_bound()

    def rows(self, num_tokens: int) -> Tuple[int, int]:
        return even_shard(num_tokens, self.rank, self.world_size)

    def partial_out(self, num_tokens: int) -> torch.Tensor:
        nbytes = num_tokens * self.hidden * 2
        return self._pull_buf[:nbytes].view(torch.bfloat16).view(num_tokens, self.hidden)

    def _stage(self, partial: torch.Tensor) -> torch.Tensor:
        staged = self.partial_out(partial.shape[0])
        if partial.data_ptr() != staged.data_ptr():
            staged.copy_(partial)
        return staged

    def site_bf16(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: Optional[float] = None,
    ) -> torch.Tensor:
        """Option B: AR -> local residual += x -> RMSNorm -> multicast BF16."""
        T = partial.shape[0]
        row0, rows = self.rows(T)
        staged = self._stage(partial)
        out_bf16 = (
            self._symm_out[: T * self.hidden * 2]
            .view(torch.bfloat16)
            .view(T, self.hidden)
        )
        fused_all_reduce.pull.all_reduce_add_rmsnorm_bf16(
            self._comm,
            staged,
            self._pull_mc,
            residual,
            norm_weight,
            self.eps if eps is None else float(eps),
            out_bf16,
            self._symm_out_mc,
            row0=row0,
            rows=rows,
            num_blocks=self._num_blocks,
            rows_per_group=self._rows_per_group,
        )
        return out_bf16

    def site_fp8_only(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: Optional[float] = None,
    ) -> PreQuantFp8Pair:
        """Option C: AR -> local residual += x -> RMSNorm -> multicast FP8 + TMA col-major scales."""
        T = partial.shape[0]
        H = self.hidden
        row0, rows = self.rows(T)
        staged = self._stage(partial)

        fp8_bytes = T * H
        scale_offset = _ceil_align(fp8_bytes, _SCALE_ALIGN_BYTES)
        num_groups = H // GROUP
        ld = _tma_aligned_rows(T)
        scale_bytes = num_groups * ld * 4

        out_fp8 = self._symm_out[:fp8_bytes].view(torch.float8_e4m3fn).view(T, H)
        scales = (
            self._symm_out[scale_offset : scale_offset + scale_bytes]
            .view(torch.float32)
            .view(num_groups, ld)
            .t()[:T]
        )
        scales_mc = self._symm_out_mc + scale_offset

        fused_all_reduce.pull.all_reduce_add_rmsnorm_fp8_only(
            self._comm,
            staged,
            self._pull_mc,
            residual,
            norm_weight,
            self.eps if eps is None else float(eps),
            out_fp8,
            self._symm_out_mc,
            scales,
            scales_mc,
            row0=row0,
            rows=rows,
            num_blocks=self._num_blocks,
            rows_per_group=self._rows_per_group,
        )
        return PreQuantFp8Pair((out_fp8, scales))

    def site_capture_residual(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Capture mode: AR -> local residual += x -> multicast full post-add BF16 residual."""
        T = partial.shape[0]
        row0, rows = self.rows(T)
        staged = self._stage(partial)
        out_res = (
            self._symm_out[: T * self.hidden * 2]
            .view(torch.bfloat16)
            .view(T, self.hidden)
        )
        fused_all_reduce.pull.all_reduce_add_residual_capture(
            self._comm,
            staged,
            self._pull_mc,
            residual,
            out_res,
            self._symm_out_mc,
            row0=row0,
            rows=rows,
            num_blocks=self._num_blocks,
            rows_per_group=self._rows_per_group,
        )
        return out_res

    def log_first_forward(self, num_tokens: int, *, in_bcg: bool) -> None:
        if not self._logged_first_forward and self.rank == 0:
            self._logged_first_forward = True
            logger.debug(
                "ML4 pull all-reduce fusion first forward: M=%d bcg=%s capturing=%s "
                "blocks=%d rows_per_group=%d",
                num_tokens,
                in_bcg,
                torch.cuda.is_current_stream_capturing(),
                self._num_blocks,
                self._rows_per_group,
            )
