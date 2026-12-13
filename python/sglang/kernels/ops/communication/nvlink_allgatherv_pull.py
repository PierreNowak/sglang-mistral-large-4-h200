from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator


SUPPORTED_WORLD_SIZES = (2, 4, 8)
_ALL_SUPPORTED_COMPILE_WORLD_SIZES = (1, 2, 4, 8)
SUPPORTED_UNROLLS = (4, 8)
_REMOTE_LOAD_HINTS = {
    "l1_no_allocate": 0,
    "cs": 1,
}
DEFAULT_NUM_BLOCKS = 32
DEFAULT_UNROLL = 8
DEFAULT_REMOTE_LOAD_HINT = "l1_no_allocate"


@cache_once
def get_nvlink_allgatherv_pull_module(
    world_size: int,
    unroll: int = DEFAULT_UNROLL,
    remote_load_hint: str = DEFAULT_REMOTE_LOAD_HINT,
) -> Module:
    """Lazily JIT-compile and cache the NVLink P2P pull all_gatherv module."""
    if world_size not in _ALL_SUPPORTED_COMPILE_WORLD_SIZES:
        raise ValueError(
            f"Unsupported world_size={world_size} for nvlink_allgatherv_pull; "
            f"expected one of {_ALL_SUPPORTED_COMPILE_WORLD_SIZES}"
        )
    if unroll not in SUPPORTED_UNROLLS:
        raise ValueError(
            f"Unsupported unroll={unroll} for nvlink_allgatherv_pull; "
            f"expected one of {SUPPORTED_UNROLLS}"
        )
    if remote_load_hint not in _REMOTE_LOAD_HINTS:
        raise ValueError(
            f"Unsupported remote_load_hint={remote_load_hint!r}; "
            f"expected one of {tuple(_REMOTE_LOAD_HINTS)}"
        )
    hint_id = _REMOTE_LOAD_HINTS[remote_load_hint]
    args = make_cpp_args(world_size, unroll, hint_id)
    cls_name = f"NvlinkAllGatherVPull<{args}>"
    wrappers = [
        ("nvlink_allgatherv_pull_int32", f"{cls_name}::run"),
        ("get_kernel_attrs", f"{cls_name}::get_kernel_attrs"),
    ]
    if world_size == 1:
        wrappers.append(
            (
                "nvlink_allgatherv_pull_int32_local_selftest",
                f"{cls_name}::run_local_selftest",
            )
        )
    return load_jit(
        "nvlink_allgatherv_pull",
        *args,
        cuda_files=["distributed/nvlink_allgatherv_pull.cuh"],
        cuda_wrappers=wrappers,
    )


def nvlink_allgatherv_pull_int32(
    comm: Communicator,
    out: torch.Tensor,
    row_offsets: list[int],
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    *,
    unroll: int = DEFAULT_UNROLL,
    remote_load_hint: str = DEFAULT_REMOTE_LOAD_HINT,
) -> None:
    """Run direct NVLink P2P pull all_gatherv of int32 rows from each rank's pull workspace.

    Each rank ``r`` must already have written its ``[row_offsets[r+1] - row_offsets[r], cols]``
    int32 slice into its CARv2 pull workspace (``pull_bufs[r]``) on the current CUDA stream.
    Rank ``r``'s rows are written contiguously to ``out[row_offsets[r] : row_offsets[r+1], :]``.
    """
    module = get_nvlink_allgatherv_pull_module(
        comm.world_size, unroll=unroll, remote_load_hint=remote_load_hint
    )
    module.nvlink_allgatherv_pull_int32(comm, out, row_offsets, int(num_blocks))


def _get_carv2(tp_group):
    """Return the group's CustomAllReduceV2 instance, or None if unavailable."""
    if tp_group is None:
        return None
    ca_comm = getattr(tp_group, "ca_comm", None)
    if ca_comm is None:
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if not isinstance(ca_comm, CustomAllReduceV2):
        return None
    return ca_comm


def can_use_nvlink_allgatherv_pull_shape(
    tp_group,
    rows_per_rank: Sequence[int],
    cols: int,
) -> bool:
    """Return True if direct NVLink P2P pull all_gatherv supports this group & shape.

    Checks all world-uniform prerequisites that do not depend on a pre-allocated
    output tensor (useful before slicing Q / allocating ``topk_result``).
    """
    if torch.version.hip is not None:
        return False
    ca_comm = _get_carv2(tp_group)
    if ca_comm is None or ca_comm.disabled or not ca_comm._has_pull:
        return False
    world_size = ca_comm.world_size
    if world_size not in SUPPORTED_WORLD_SIZES:
        return False
    if len(rows_per_rank) != world_size:
        return False
    if cols <= 0 or cols % 4 != 0:
        return False
    max_peer_rows = 0
    for r in rows_per_rank:
        if r < 0:
            return False
        if r > max_peer_rows:
            max_peer_rows = r
    max_peer_bytes = max_peer_rows * cols * 4
    if not (0 < max_peer_bytes <= ca_comm._max_pull_size):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    return True


def can_use_nvlink_allgatherv_pull(
    tp_group,
    rows_per_rank: Sequence[int],
    cols: int,
    out: torch.Tensor,
) -> bool:
    """Return True if direct NVLink P2P pull all_gatherv can safely run for this call.

    All checks depend only on world-uniform metadata and ``out`` layout so every
    rank takes the same dispatch decision.
    """
    if not can_use_nvlink_allgatherv_pull_shape(tp_group, rows_per_rank, cols):
        return False
    ca_comm = _get_carv2(tp_group)
    if ca_comm is None:
        return False
    total_rows = sum(rows_per_rank)
    if (
        not out.is_cuda
        or out.ndim != 2
        or out.shape[0] != total_rows
        or out.shape[1] != cols
        or not out.is_contiguous()
        or out.dtype != torch.int32
        or out.data_ptr() % 16 != 0
    ):
        return False
    is_pull_fn = getattr(ca_comm, "is_pull_buffer", None)
    if is_pull_fn is not None and is_pull_fn(out):
        return False
    return True


def alloc_nvlink_allgatherv_pull_input(
    tp_group,
    local_rows: int,
    cols: int,
) -> torch.Tensor:
    """Return a zero-copy ``[local_rows, cols]`` int32 view into this rank's CARv2 pull buffer.

    Finalizes ``ca_comm.obj`` (collective on first use) before slicing ``pull_bufs[rank]``.
    """
    ca_comm = _get_carv2(tp_group)
    if ca_comm is None or ca_comm.disabled or not ca_comm._has_pull:
        raise RuntimeError(
            "alloc_nvlink_allgatherv_pull_input requires an active CustomAllReduceV2 with pull plane"
        )
    if local_rows < 0 or cols <= 0 or cols % 4 != 0:
        raise ValueError(
            f"Invalid shape ({local_rows}, {cols}); need local_rows >= 0 and cols > 0 multiple of 4"
        )
    nbytes = local_rows * cols * 4
    if nbytes > ca_comm._max_pull_size:
        raise ValueError(
            f"Requested {nbytes} bytes exceeds CARv2 pull buffer capacity ({ca_comm._max_pull_size})"
        )
    # Ensure symmetric workspace is finalized and Communicator handle is built.
    _ = ca_comm.obj
    pull_bufs = ca_comm._lease.data.pull_buffers
    if pull_bufs is None:
        raise RuntimeError("CARv2 pull workspace has no pull_buffers after finalization")
    pull_buf = pull_bufs[ca_comm.rank]
    return pull_buf[:nbytes].view(torch.int32).view(local_rows, cols)


def run_nvlink_allgatherv_pull(
    tp_group,
    rows_per_rank: Sequence[int],
    out: torch.Tensor,
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    *,
    unroll: int = DEFAULT_UNROLL,
    remote_load_hint: str = DEFAULT_REMOTE_LOAD_HINT,
) -> None:
    """Compute prefix-sum ``row_offsets`` and run NVLink P2P pull all_gatherv into ``out``."""
    ca_comm = _get_carv2(tp_group)
    if ca_comm is None or ca_comm.disabled or not ca_comm._has_pull:
        raise RuntimeError(
            "run_nvlink_allgatherv_pull requires an active CustomAllReduceV2 with pull plane"
        )
    row_offsets: list[int] = [0]
    acc = 0
    for r in rows_per_rank:
        acc += int(r)
        row_offsets.append(acc)
    nvlink_allgatherv_pull_int32(
        ca_comm.obj,
        out,
        row_offsets,
        num_blocks=num_blocks,
        unroll=unroll,
        remote_load_hint=remote_load_hint,
    )


__all__ = [
    "DEFAULT_NUM_BLOCKS",
    "DEFAULT_REMOTE_LOAD_HINT",
    "DEFAULT_UNROLL",
    "SUPPORTED_UNROLLS",
    "SUPPORTED_WORLD_SIZES",
    "alloc_nvlink_allgatherv_pull_input",
    "can_use_nvlink_allgatherv_pull",
    "can_use_nvlink_allgatherv_pull_shape",
    "get_nvlink_allgatherv_pull_module",
    "nvlink_allgatherv_pull_int32",
    "run_nvlink_allgatherv_pull",
]
