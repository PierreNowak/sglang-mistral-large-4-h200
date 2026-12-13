import logging
import math
from collections.abc import Callable, Iterable, Iterator
from typing import Optional, Union

import regex as re
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.configs.model_config import dsa_kv_source_layers
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.dsa.utils import (
    maybe_prefetch_next_full_attention_kv,
)
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.communication import ml4_pull_ar_fusion
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import (
    append_stages,
    get_attn_tp_context,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layernorm import LayerNorm, PreQuantFp8Pair as _PreQuantFp8Pair
from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.modelopt_quant import (
    _BLOCK_FP8_ALGOS,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.models.deepseek_common.utils import (
    _get_llama_4_scaling,
    supports_sm90_deepgemm_block128_fp8,
)
from sglang.srt.models.deepseek_v2 import (
    DeepseekV2AttentionMLA,
    DeepseekV2DecoderLayer,
    DeepseekV2MLP,
    DeepseekV2Model,
    DeepseekV3ForCausalLM,
)
from sglang.srt.models.mistral_large_3 import MistralLarge3ForCausalLM
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_platform,
)
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk
from sglang.srt.utils import BumpAllocator, is_hip

logger = logging.getLogger(__name__)

_LEROPE_ALPHA = "model.lerope_alpha"
_KV_A_TINY_GEMM_MAX_M = 16


def _uses_ml4_push_plane_fusion(hidden_size: int) -> bool:
    """Fuse TP all-reduce + residual add + RMSNorm on SM90+ push plane."""
    if not envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.get():
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    parallel = get_parallel()
    return bool(
        not is_hip()
        and get_platform().is_sm90
        and hidden_size % 256 == 0
        and parallel.tp_size > 1
        and parallel.attn_tp_size == parallel.tp_size
        and parallel.attn_cp_size == 1
        and not parallel.enable_prefill_cp
        and parallel.pp_size == 1
        and not is_dp_attention_enabled()
        and not is_dense_ffn_fully_dp()
        and get_moe_a2a_backend().is_none()
        and get_exec().comm.flashinfer_allreduce_fusion_backend is None
    )


def kv_source_layer_ids(config: PretrainedConfig) -> list[int]:
    return dsa_kv_source_layers(config) or list(range(config.num_hidden_layers))


def layer_flag(config: PretrainedConfig, name: str, layer_id: int) -> bool:
    flags = getattr(config, name, None)
    return flags is not None and bool(flags[layer_id])


class IdentityRotaryEmbedding(nn.Module):
    """A cos=1, sin=0 table: the fused indexer kernels then leave the rope slice as is."""

    def __init__(self, like: DeepseekScalingRotaryEmbedding):
        super().__init__()
        rows, width = like.cos_sin_cache.shape
        cache = torch.cat(
            [
                torch.ones(rows, width // 2, dtype=torch.float32),
                torch.zeros(rows, width // 2, dtype=torch.float32),
            ],
            dim=-1,
        ).to(like.cos_sin_cache.device)
        self.register_buffer("cos_sin_cache", cache, persistent=False)
        self.head_size = like.head_size
        self.rotary_dim = like.rotary_dim
        self.is_neox_style = like.is_neox_style

    def forward(self, positions, query, key, *args, **kwargs):
        return query, key


class _StaticZeroPool:
    """Reusable zero buffers eliminating per-step ``new_zeros`` memsets.

    Maintains two disjoint pools per ``(device, dtype)``:
    - ``read_only=True``: strictly immutable zeros (NoPE ``q_pe``/``k_pe``,
      NoPE KV-consumer ``latent_cache``).
    - ``read_only=False``: separate zero-initialized scratch for RoPE
      KV-consumer ``latent_cache``, whose tail ``k_pe`` slice is mutated
      in-place by ``rotary_emb`` (writing ``+-0.0``) and never read by
      attention or stored to the KV cache.
    """

    # Cap persistent cache at 32M elements (64 MB in bf16) per pool so a
    # one-off huge prefill never permanently pins excessive VRAM.
    _MAX_CACHED_ELEMS = 32 * 1024 * 1024

    def __init__(self) -> None:
        self._ro_buffers: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._rw_scratch_buffers: dict[
            tuple[torch.device, torch.dtype], torch.Tensor
        ] = {}
        # Pin any buffer whose data_ptr() was observed during CUDA graph
        # capture so later eager buffer growth never frees a graph-baked tensor.
        self._graph_pinned: dict[int, torch.Tensor] = {}

    def get(
        self,
        like: torch.Tensor,
        shape: tuple[int, ...],
        *,
        read_only: bool,
    ) -> torch.Tensor:
        numel = math.prod(shape)
        if numel == 0:
            return like.new_empty(shape)
        if not like.is_cuda or numel > self._MAX_CACHED_ELEMS:
            return like.new_zeros(shape)
        store = self._ro_buffers if read_only else self._rw_scratch_buffers
        key = (like.device, like.dtype)
        capturing = torch.cuda.is_current_stream_capturing()
        buf = store.get(key)
        if buf is None or buf.numel() < numel:
            # Never store a graph-pool allocation in the persistent cache.
            if capturing:
                return like.new_zeros(shape)
            buf = torch.zeros(numel, dtype=like.dtype, device=like.device)
            store[key] = buf
        elif capturing:
            self._graph_pinned[id(buf)] = buf
        return buf[:numel].view(shape)


class MistralLarge4AttentionMLA(DeepseekV2AttentionMLA):
    def __init__(
        self,
        config: PretrainedConfig,
        *,
        layer_id: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        skip_rope: bool = False,
        **kwargs,
    ) -> None:
        has_rope = not layer_flag(config, "nope_layer_flags", layer_id)
        # NoPE layers fold the rope width into the content head and keep a
        # zero rope slice so the latent cache layout stays uniform.
        super().__init__(
            config=config,
            layer_id=layer_id,
            qk_nope_head_dim=(
                qk_nope_head_dim if has_rope else qk_nope_head_dim + qk_rope_head_dim
            ),
            qk_rope_head_dim=qk_rope_head_dim,
            quant_config=quant_config,
            prefix=prefix,
            skip_rope=skip_rope or not has_rope,
            **kwargs,
        )
        self.has_rope = has_rope
        self.kv_source_layer_id = kv_source_layer_ids(config)[layer_id]
        if not has_rope:
            self._build_nope_projections(quant_config=quant_config, prefix=prefix)
        if self.kv_source_layer_id != layer_id:
            self.kv_a_proj_with_mqa = None
            self.kv_a_layernorm = None
            self.save_kv_cache = False

        self.ssmax_scaling_s: Optional[nn.Parameter] = None
        self.ssmax_scaling_b: Optional[nn.Parameter] = None
        if config.ssmax_scaling:
            self.ssmax_scaling_s = self._sharded_head_param()
            self.ssmax_scaling_b = self._sharded_head_param()
        self._fused_ssmax_fn = None
        if (
            self.ssmax_scaling_s is not None
            and not is_hip()
            and envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.get()
        ):
            from sglang.kernels.ops.attention.ssmax import fused_ssmax

            self._fused_ssmax_fn = fused_ssmax
        self._use_static_zeros = envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.get()
        self._use_alt_stream_overlap = envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.get()
        # forward_mla.py:970 mutates q_pe in-place only if llama_4_scaling is active.
        self._static_zeros_q_pe_safe = getattr(config, "llama_4_scaling", None) is None
        self._static_zero_pool: Optional[_StaticZeroPool] = (
            _StaticZeroPool() if self._use_static_zeros else None
        )
        if self.indexer is not None:
            self.indexer.q_input_norm = LayerNorm(
                self.hidden_size,
                eps=config.indexer_norm_eps,
            )
        self._kv_a_tiny_gemm_fn = None
        if (
            envs.SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS.get()
            and not is_hip()
            and get_platform().is_sm90
            and self.kv_a_proj_with_mqa is not None
            and isinstance(
                self.kv_a_proj_with_mqa.quant_method, UnquantizedLinearMethod
            )
            and self.kv_a_proj_with_mqa.bias is None
            and self.kv_a_proj_with_mqa.weight.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import (
                can_use_tiny_gemm,
                tiny_gemm_bf16,
            )

            n, k = self.kv_a_proj_with_mqa.weight.shape
            if can_use_tiny_gemm(n, k):
                self._kv_a_tiny_gemm_fn = tiny_gemm_bf16

    def _build_nope_projections(
        self, *, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        self.qk_head_dim = self.qk_nope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.attn_mqa.scaling = self.scaling
        self.attn_mha.scaling = self.scaling
        if hasattr(self, "attn_mqa_for_dcp_decode"):
            self.attn_mqa_for_dcp_decode.scaling = self.scaling
        self.q_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
            parallel_group="attn_tp",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            self.hidden_size,
            self.kv_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("kv_a_proj_with_mqa", prefix),
        )

    def is_dcp_q_replicate_phase(self, forward_batch: ForwardBatch) -> bool:
        # prepare_q_latent_without_q_lora projects (and SSMax-scales) local
        # heads only, so DCP must all-gather Q rather than replicate it.
        return False

    def _sharded_head_param(self) -> nn.Parameter:
        param = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(param, {"weight_loader": sharded_weight_loader(0)})
        return param

    def _apply_ssmax(self, q: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.ssmax_scaling_s is None:
            return q
        if self._fused_ssmax_fn is not None:
            return self._fused_ssmax_fn(
                q,
                positions,
                self.ssmax_scaling_s,
                self.ssmax_scaling_b,
                in_place=True,
                cast_factor_to_input_dtype=True,
            )
        factor = (
            torch.log1p(positions.to(torch.float32)).unsqueeze(-1)
            * self.ssmax_scaling_s
            + self.ssmax_scaling_b
        )
        return q * factor.unsqueeze(-1).to(q.dtype)

    def _make_consumer_latent_placeholder(
        self,
        hidden_states: torch.Tensor,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Attention reads the provider's cache; this placeholder is never stored.
        latent_dim = self.kv_lora_rank + (
            self.qk_rope_head_dim if self.has_rope else 0
        )
        if isinstance(hidden_states, tuple):
            like_dtype = dtype or torch.bfloat16
            rows = hidden_states[0].shape[0]
            device = hidden_states[0].device
            latent_cache = torch.zeros(
                (rows, latent_dim), dtype=like_dtype, device=device
            )
        elif self._static_zero_pool is not None:
            latent_cache = self._static_zero_pool.get(
                hidden_states,
                (hidden_states.shape[0], latent_dim),
                read_only=not self.has_rope,
            )
        else:
            latent_cache = hidden_states.new_zeros(
                hidden_states.shape[0], latent_dim
            )
        return latent_cache, latent_cache[..., : self.kv_lora_rank]

    def _project_kv_a(self, hidden_states: torch.Tensor) -> torch.Tensor:
        use_sm90_tiny = (
            envs.SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS.get()
            and get_platform().is_sm90
            and not get_exec().deterministic.enable_deterministic_inference
            and not is_batch_invariant_mode_enabled()
        )
        kv_a_max_m = 32 if use_sm90_tiny else _KV_A_TINY_GEMM_MAX_M
        if (
            use_sm90_tiny
            and self._kv_a_tiny_gemm_fn is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 1 <= hidden_states.shape[0] <= kv_a_max_m
            and hidden_states.is_contiguous()
            and not getattr(self.kv_a_proj_with_mqa, "set_lora", False)
            and self.kv_a_proj_with_mqa.weight.dtype == torch.bfloat16
            and self.kv_a_proj_with_mqa.weight.is_contiguous()
        ):
            return self._kv_a_tiny_gemm_fn(
                hidden_states, self.kv_a_proj_with_mqa.weight
            )
        return self.kv_a_proj_with_mqa(hidden_states)[0]

    def prepare_q_latent_without_q_lora(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        q_replicate_active: bool,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            self._use_alt_stream_overlap
            and self.alt_stream is not None
            and not is_hip()
            and not isinstance(hidden_states, tuple)
            and hidden_states.is_cuda
            and hidden_states.shape[0] > 0
            and self.use_dsa
            and self.indexer is not None
            and self.should_run_indexer(prev_topk_indices)
            and get_is_capture_mode()
            and not is_in_breakable_cuda_graph()
            and forward_batch.attn_cp_metadata is None
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        ):
            current_stream = torch.cuda.current_stream()
            capturing = torch.cuda.is_current_stream_capturing()
            self.alt_stream.wait_stream(current_stream)
            if not capturing:
                hidden_states.record_stream(self.alt_stream)
                if self.ssmax_scaling_s is not None:
                    positions.record_stream(self.alt_stream)
            topk_indices = self._select_topk(
                positions, hidden_states, forward_batch, prev_topk_indices
            )
            # Issued after the indexer so the join stays on the main lane at
            # graph replay and never nests alt_stream inside the indexer's own
            # alt_stream stages; on GPU, q_proj + SSMax + kv_a overlap with
            # paged MQA logits + topk (or the full indexer when dual-stream is
            # off inside the indexer).
            q_pre_quant = hidden_states.__dict__.pop("_sm90_fp8_pre_quant", None)
            q_in = (
                q_pre_quant
                if (
                    q_pre_quant is not None
                    and not q_replicate_active
                    and isinstance(q_pre_quant, tuple)
                    and len(q_pre_quant) == 2
                    and q_pre_quant[0].shape[0] == hidden_states.shape[0]
                )
                else hidden_states
            )
            if q_in is not hidden_states and not capturing:
                q_in[0].record_stream(self.alt_stream)
                q_in[1].record_stream(self.alt_stream)
            with torch.cuda.stream(self.alt_stream):
                q = self.q_proj(q_in)[0].view(
                    -1, self.num_local_heads, self.qk_head_dim
                )
                # SSMax is a per-token, per-head scalar, so it commutes with RoPE.
                q = self._apply_ssmax(q, positions)
                if self.save_kv_cache:
                    latent_cache = self._project_kv_a(hidden_states)
                    k_nope = self.kv_a_layernorm(latent_cache[..., : self.kv_lora_rank])
            current_stream.wait_stream(self.alt_stream)
            if not capturing:
                q.record_stream(current_stream)
                if self.save_kv_cache:
                    latent_cache.record_stream(current_stream)
                    k_nope.record_stream(current_stream)
            if not self.save_kv_cache:
                latent_cache, k_nope = self._make_consumer_latent_placeholder(
                    hidden_states
                )
            return q, latent_cache, k_nope.unsqueeze(1), topk_indices

        if isinstance(hidden_states, tuple):
            assert (
                not self.save_kv_cache
                and not self.should_run_indexer(prev_topk_indices)
                and not q_replicate_active
            ), (
                f"Layer {self.layer_id} received FP8-only hidden_states but requires BF16 "
                f"(save_kv_cache={self.save_kv_cache}, skip_topk={self.skip_topk}, "
                f"q_replicate_active={q_replicate_active})"
            )
            q_in = hidden_states
        else:
            q_pre_quant = hidden_states.__dict__.pop("_sm90_fp8_pre_quant", None)
            q_in = (
                q_pre_quant
                if (
                    q_pre_quant is not None
                    and not q_replicate_active
                    and isinstance(q_pre_quant, tuple)
                    and len(q_pre_quant) == 2
                    and q_pre_quant[0].shape[0] == hidden_states.shape[0]
                )
                else hidden_states
            )
        q = self.q_proj(q_in)[0].view(
            -1, self.num_local_heads, self.qk_head_dim
        )
        # SSMax is a per-token, per-head scalar, so it commutes with RoPE.
        q = self._apply_ssmax(q, positions)
        if self.save_kv_cache:
            latent_cache = self._project_kv_a(hidden_states)
            k_nope = self.kv_a_layernorm(latent_cache[..., : self.kv_lora_rank])
        else:
            latent_cache, k_nope = self._make_consumer_latent_placeholder(
                q if isinstance(hidden_states, tuple) else hidden_states
            )
        topk_indices = self._select_topk(
            positions, hidden_states, forward_batch, prev_topk_indices
        )
        return q, latent_cache, k_nope.unsqueeze(1), topk_indices

    def _select_topk(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not self.use_dsa:
            return None
        if not self.should_run_indexer(prev_topk_indices):
            return maybe_capture_indexer_topk(self.layer_id, prev_topk_indices)
        if self.indexer.should_defer_q_input_norm(forward_batch):
            q_lora = hidden_states
        elif (
            envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.get()
            and get_platform().is_sm90
            and not get_exec().deterministic.enable_deterministic_inference
            and not is_batch_invariant_mode_enabled()
            and not is_hip()
            and not torch.compiler.is_compiling()
            and not is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_target_verify()
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] > 8
            and hidden_states.shape[1] == 6144
            and getattr(self.indexer, "q_input_norm", None) is not None
            and self.indexer.q_input_norm.elementwise_affine
            and supports_sm90_deepgemm_block128_fp8(self.indexer.wq_b)
        ):
            from sglang.kernels.ops.layernorm.fast_bf16_norm_fp8_quant_jit import (
                fast_bf16_layernorm_fp8_quant,
            )

            q_norm = self.indexer.q_input_norm
            q_lora = _PreQuantFp8Pair(
                fast_bf16_layernorm_fp8_quant(
                    hidden_states,
                    q_norm.weight,
                    q_norm.bias if q_norm.use_bias else None,
                    q_norm.variance_epsilon,
                )
            )
        else:
            q_lora = self.indexer.q_input_norm(hidden_states)
        return self.run_mla_indexer(
            hidden_states,
            q_lora,
            positions,
            forward_batch,
        )

    def _split_q_nope_pe(
        self, q: torch.Tensor, latent_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.has_rope:
            return super()._split_q_nope_pe(q, latent_cache)
        if self._static_zero_pool is not None:
            q_pe = (
                self._static_zero_pool.get(
                    q, (*q.shape[:-1], self.qk_rope_head_dim), read_only=True
                )
                if self._static_zeros_q_pe_safe
                else q.new_zeros(*q.shape[:-1], self.qk_rope_head_dim)
            )
            k_pe = self._static_zero_pool.get(
                latent_cache,
                (latent_cache.shape[0], 1, self.qk_rope_head_dim),
                read_only=True,
            )
            return q, q_pe, k_pe
        q_pe = q.new_zeros(*q.shape[:-1], self.qk_rope_head_dim)
        k_pe = latent_cache.new_zeros(latent_cache.shape[0], 1, self.qk_rope_head_dim)
        return q, q_pe, k_pe


class MistralLarge4DecoderLayer(DeepseekV2DecoderLayer):
    attention_cls = MistralLarge4AttentionMLA

    def _build_stages(
        self,
        *,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        qkv_latent_func: Optional[Callable],
        **modules,
    ):
        if (
            self.is_nextn
            or not _uses_ml4_push_plane_fusion(self.config.hidden_size)
        ):
            return super()._build_stages(
                input_layernorm=input_layernorm,
                post_attention_layernorm=post_attention_layernorm,
                qkv_latent_func=qkv_latent_func,
                **modules,
            )
        from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
            CustomAllReduceFusion,
        )

        fusions = CustomAllReduceFusion(
            hidden_size=self.config.hidden_size,
            defers_finalize=False,
        )
        attn, ffn = self.stage_facts(
            self.config, self.layer_id, is_nextn=self.is_nextn, **modules
        )
        attn_boundary, ffn_boundary = append_stages(
            (
                attn,
                input_layernorm,
                {"qkv_latent_func": qkv_latent_func, "fusions": fusions},
            ),
            (ffn, post_attention_layernorm, {"fusions": fusions}),
        )
        return attn_boundary, ffn_boundary


class MistralLarge4Model(DeepseekV2Model):
    decoder_layer_cls = MistralLarge4DecoderLayer

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        if _uses_ml4_push_plane_fusion(config.hidden_size):
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                register_fused_all_reduce_comm,
            )

            # 5 MiB push slot fits all 384 rows at hidden_size=6144 BF16 (4.5 MiB).
            register_fused_all_reduce_comm(max_push_size=5 * 1024 * 1024)
        super().__init__(config, quant_config, prefix=prefix)
        self.lerope_alpha: Optional[nn.Parameter] = None
        if config.lerope:
            self.lerope_alpha = nn.Parameter(
                torch.empty(config.qk_rope_head_dim // 2, dtype=torch.float32),
                requires_grad=False,
            )
        self._share_provider_attention()
        self._skip_rope_on_nope_indexers()
        if envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.get():
            shared_zero_pool = _StaticZeroPool()
            for attn in self.local_attention_layers():
                attn._static_zero_pool = shared_zero_pool
        if (
            envs.SGLANG_ENABLE_SM90_DSA_FAST_PATH.get()
            and get_platform().is_sm90
            and not get_exec().deterministic.enable_deterministic_inference
        ):
            for attn in self.local_attention_layers():
                if attn.indexer is not None:
                    attn.indexer.tp_split_min_rows = 1024
                    attn.indexer._defer_q_input_norm = True
        if (
            envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.get()
            and get_platform().is_sm90
            and not get_exec().deterministic.enable_deterministic_inference
        ):
            for layer_id in range(self.start_layer, self.end_layer):
                layer = self.layers[layer_id]
                if hasattr(layer, "input_layernorm") and hasattr(
                    layer.self_attn, "q_proj"
                ):
                    layer.input_layernorm.enable_sm90_fp8_pre_quant(
                        consumer_linear=layer.self_attn.q_proj,
                        min_tokens=1024,
                        skip_bf16=(
                            not layer.self_attn.save_kv_cache
                            and bool(getattr(layer.self_attn, "skip_topk", False))
                            and not getattr(layer.self_attn, "is_nextn", False)
                        ),
                    )
        self._pull_ar_fusion = self._maybe_init_pull_ar_fusion(config)

    def _maybe_init_pull_ar_fusion(
        self, config: PretrainedConfig
    ) -> Optional[ml4_pull_ar_fusion.ML4PullArFusion]:
        if not ml4_pull_ar_fusion.requested():
            return None
        layers = self.layers[self.start_layer : self.end_layer]
        if not layers:
            return None
        if not hasattr(self.norm, "weight") or self.norm.weight.dtype != torch.bfloat16:
            logger.debug(
                "ML4 pull AR+AddRMSNorm+FP8 fusion skipped: final norm weight is not BF16"
            )
            return None
        for layer in layers:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                if (
                    norm.weight.dtype != torch.bfloat16
                    or norm.fp32_residual
                    or norm.cast_x_before_out_mul
                ):
                    logger.debug(
                        "ML4 pull AR+AddRMSNorm+FP8 fusion skipped: layer %d norm unsupported",
                        layer.layer_id,
                    )
                    return None
            if (
                getattr(layer.self_attn.o_proj, "reduce_results", False)
                or getattr(layer.mlp, "reduce_results", False)
                or getattr(getattr(layer.mlp, "down_proj", None), "reduce_results", False)
                or getattr(layer.mlp, "_shared_expert_tp1", False)
                or getattr(layer.self_attn, "defer_cp_decode_attn_tp", False)
            ):
                logger.debug(
                    "ML4 pull AR+AddRMSNorm+FP8 fusion skipped: layer %d producer layout unsupported",
                    layer.layer_id,
                )
                return None
        return ml4_pull_ar_fusion.ML4PullArFusion.create(
            config.hidden_size, config.rms_norm_eps
        )

    @staticmethod
    def _attn_needs_bf16(layer: MistralLarge4DecoderLayer) -> bool:
        attn = layer.self_attn
        return bool(
            attn.save_kv_cache
            or not getattr(attn, "skip_topk", False)
            or getattr(attn, "is_nextn", False)
            or not supports_sm90_deepgemm_block128_fp8(attn.q_proj)
        )

    def _pull_ar_fusion_applies(
        self,
        forward_batch: ForwardBatch,
        num_tokens: int,
        pp_proxy_tensors: Optional[PPProxyTensors],
    ) -> bool:
        if self._pull_ar_fusion is None:
            return False
        mode = forward_batch.forward_mode
        return (
            pp_proxy_tensors is None
            and self.pp_group.world_size == 1
            and mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
            and not forward_batch.can_run_tbo
            and self._pull_ar_fusion.applies(num_tokens)
            and not torch.compiler.is_compiling()
            and not get_exec().deterministic.enable_deterministic_inference
            and not is_batch_invariant_mode_enabled()
            and not is_in_tc_piecewise_cuda_graph()
            and not get_forward().sp_active
            and not get_attn_tp_context().input_scattered
            and (
                is_in_breakable_cuda_graph()
                or not torch.cuda.is_current_stream_capturing()
            )
        )

    def _local_rmsnorm_for_attn(
        self,
        x_bf16: torch.Tensor,
        layer: MistralLarge4DecoderLayer,
    ):
        from sglang.kernels.ops.layernorm.fast_bf16_add_rmsnorm_fp8_quant_oop import (
            fast_bf16_rmsnorm_fp8_quant,
        )

        norm = layer.input_layernorm
        needs_bf16 = self._attn_needs_bf16(layer)
        if not needs_bf16:
            _, y_fp8, y_scale = fast_bf16_rmsnorm_fp8_quant(
                x_bf16,
                norm.weight.data,
                norm.variance_epsilon,
                write_bf16=False,
            )
            return _PreQuantFp8Pair((y_fp8, y_scale))
        if supports_sm90_deepgemm_block128_fp8(layer.self_attn.q_proj):
            y_bf16, y_fp8, y_scale = fast_bf16_rmsnorm_fp8_quant(
                x_bf16,
                norm.weight.data,
                norm.variance_epsilon,
                write_bf16=True,
            )
            y_bf16._sm90_fp8_pre_quant = (y_fp8, y_scale)
            return y_bf16
        return norm(x_bf16)

    def _forward_pull_ar_fusion(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        fusion = self._pull_ar_fusion
        assert fusion is not None
        num_tokens = hidden_states.shape[0]
        total_num_layers = self.end_layer - self.start_layer
        index_topk_share = IndexTopKShareState(forward_batch, None)
        device = positions.device
        zero_allocator = BumpAllocator(
            buffer_size=total_num_layers * 2,
            dtype=torch.float32,
            device=device,
        )
        gemm_output_zero_allocator = (
            BumpAllocator(
                buffer_size=self.gemm_output_zero_allocator_size,
                dtype=torch.float32,
                device=device,
            )
            if getattr(self, "gemm_output_zero_allocator_size", 0) > 0
            else None
        )
        llama_4_scaling: Optional[torch.Tensor] = None
        if self.llama_4_scaling_config is not None:
            llama_4_scaling = _get_llama_4_scaling(
                original_max_position_embeddings=self.llama_4_scaling_config[
                    "original_max_position_embeddings"
                ],
                scaling_beta=self.llama_4_scaling_config["beta"],
                positions=positions,
            )
        aux_hidden_states = AuxHiddenStatePacker(len(self.layers_to_capture))
        layers_to_capture = set(self.layers_to_capture)

        row0, rows = fusion.rows(num_tokens)
        residual_shard = hidden_states[row0 : row0 + rows].clone()

        if self.start_layer in layers_to_capture:
            aux_hidden_states.capture(hidden_states)

        x = self._local_rmsnorm_for_attn(hidden_states, self.layers[self.start_layer])

        for i in range(self.start_layer, self.end_layer):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.layers[i]
                attn_out = layer.self_attn(
                    positions=positions,
                    hidden_states=x,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                    llama_4_scaling=llama_4_scaling,
                    input_on_attn_tp_slices=False,
                    prev_topk_indices=index_topk_share.topk_indices,
                )
                if isinstance(attn_out, tuple):
                    attn_out, topk_indices = attn_out
                else:
                    topk_indices = None
                get_attn_tp_context().clear_attn_inputs()
                index_topk_share.update(topk_indices)

                maybe_prefetch_next_full_attention_kv(
                    forward_batch, self.next_full_attention_layer_id.get(i)
                )

                post_norm = layer.post_attention_layernorm
                if isinstance(
                    layer.mlp, DeepseekV2MLP
                ) and supports_sm90_deepgemm_block128_fp8(layer.mlp.gate_up_proj):
                    x = fusion.site_fp8_only(
                        attn_out,
                        residual_shard,
                        post_norm.weight.data,
                        post_norm.variance_epsilon,
                    )
                else:
                    x = fusion.site_bf16(
                        attn_out,
                        residual_shard,
                        post_norm.weight.data,
                        post_norm.variance_epsilon,
                    )

                mlp_alloc = (
                    None
                    if isinstance(layer.mlp, DeepseekV2MLP)
                    else gemm_output_zero_allocator
                )
                mlp_out = layer.mlp(x, forward_batch, mlp_alloc)

                next_i = i + 1
                if next_i < self.end_layer:
                    next_layer = self.layers[next_i]
                    if next_i in layers_to_capture:
                        res_full = fusion.site_capture_residual(
                            mlp_out, residual_shard
                        )
                        aux_hidden_states.capture(res_full)
                        x = self._local_rmsnorm_for_attn(res_full, next_layer)
                    elif not self._attn_needs_bf16(next_layer):
                        x = fusion.site_fp8_only(
                            mlp_out,
                            residual_shard,
                            next_layer.input_layernorm.weight.data,
                            next_layer.input_layernorm.variance_epsilon,
                        )
                    else:
                        x = fusion.site_bf16(
                            mlp_out,
                            residual_shard,
                            next_layer.input_layernorm.weight.data,
                            next_layer.input_layernorm.variance_epsilon,
                        )
                else:
                    if self.end_layer in layers_to_capture:
                        res_full = fusion.site_capture_residual(
                            mlp_out, residual_shard
                        )
                        aux_hidden_states.capture(res_full)
                        out = self.norm(res_full)
                    else:
                        out = fusion.site_bf16(
                            mlp_out,
                            residual_shard,
                            self.norm.weight.data,
                            self.norm.variance_epsilon,
                        ).clone()

        fusion.log_first_forward(num_tokens, in_bcg=is_in_breakable_cuda_graph())
        if len(aux_hidden_states) == 0:
            return out
        return out, aux_hidden_states.finalize()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self._pull_ar_fusion is not None:
            if (
                not self._pull_ar_fusion.is_bound
                and not torch.cuda.is_current_stream_capturing()
                and not torch.compiler.is_compiling()
            ):
                # Bind lazily on the first eager warmup forward (even if M < min_tokens)
                # so symm_out & CARv2 pull buffers are ready before any BCG capture.
                self._pull_ar_fusion.ensure_bound()
            num_tokens = (
                input_embeds.shape[0]
                if input_embeds is not None
                else input_ids.shape[0]
            )
            if self._pull_ar_fusion_applies(
                forward_batch, num_tokens, pp_proxy_tensors
            ):
                hidden_states = (
                    self.embed_tokens(input_ids)
                    if input_embeds is None
                    else input_embeds
                )
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.ndim == 2
                    and hidden_states.shape[1] == self.config.hidden_size
                ):
                    return self._forward_pull_ar_fusion(
                        positions, hidden_states, forward_batch
                    )
                input_embeds = hidden_states
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def local_attention_layers(self) -> list[MistralLarge4AttentionMLA]:
        return [
            self.layers[layer_id].self_attn
            for layer_id in range(self.start_layer, self.end_layer)
        ]

    def _share_provider_attention(self) -> None:
        for attn in self.local_attention_layers():
            source = attn.kv_source_layer_id
            if source == attn.layer_id:
                continue
            if source < self.start_layer:
                raise NotImplementedError(
                    f"Layer {attn.layer_id} reads the KV cache of layer {source}, "
                    "which belongs to another pipeline stage."
                )
            provider = self.layers[source].self_attn
            # Graph capture indexes attention modules by layer_id, so a consumer
            # must hold the provider's modules rather than equal copies.
            attn.attn_mqa = provider.attn_mqa
            attn.attn_mha = provider.attn_mha
            # Under DCP every DSA attention call goes through this module.
            if hasattr(provider, "attn_mqa_for_dcp_decode"):
                attn.attn_mqa_for_dcp_decode = provider.attn_mqa_for_dcp_decode

    def _skip_rope_on_nope_indexers(self) -> None:
        identity = None
        for attn in self.local_attention_layers():
            if attn.indexer is None or not layer_flag(
                self.config, "indexer_nope_layer_flags", attn.layer_id
            ):
                continue
            if identity is None:
                identity = IdentityRotaryEmbedding(attn.indexer.rotary_emb)
            attn.indexer.rotary_emb = identity


_ML3_REMAPPING = {
    pattern: target
    for pattern, target in MistralLarge3ForCausalLM.remapping.items()
    if "fake_quantizer" not in pattern
}

# fmt: off
MISTRAL_LARGE_4_REMAPPING = {
    **_ML3_REMAPPING,
    r"layers\.(\d+)\.attention\.ssmax_scaling\.([sb])": r"model.layers.\1.self_attn.ssmax_scaling_\2",  # noqa: E501
    r"layers\.(\d+)\.attention\.indexer\.(wq_b|wk|weights_proj|k_norm|q_input_norm)\.(\w+)": r"model.layers.\1.self_attn.indexer.\2.\3",  # noqa: E501
    r"layers\.(\d+)\.attention\.indexer\.ssmax_scaling\.([sb])": r"model.layers.\1.self_attn.indexer.ssmax_scaling_\2",  # noqa: E501
    r"lerope\.alpha": _LEROPE_ALPHA,
}
# fmt: on

_ROUTED_EXPERTS = re.compile(r"layers\.(\d+)\.experts")
_PACKED_SHARDS = {".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"}

_KV_PROJECTION = re.compile(r"layers\.(\d+)\.attention\.(?:wkv_a_with_mqa|kv_a_norm)\.")
# The Pixtral wrapper loads these itself; a text-only config leaves them unused.
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def mistral_large_4_weight_name(
    name: str, *, kv_sources: list[int], block_quant: bool
) -> Optional[str]:
    """Map a consolidated checkpoint tensor to its parameter, or None to skip it."""
    if name.startswith(("mtp_", *_VISION_PREFIXES)):
        return None
    if block_quant and name.endswith(".qscale_act"):
        # Block FP8 quantizes activations dynamically.
        return None
    projection = _KV_PROJECTION.match(name)
    if projection is not None:
        layer_id = int(projection.group(1))
        if kv_sources[layer_id] != layer_id:
            return None

    for pattern, target in MISTRAL_LARGE_4_REMAPPING.items():
        if re.fullmatch(pattern, name):
            name = re.sub(pattern, target, name)
            break
    else:
        raise ValueError(f"Unrecognized Mistral Large 4 weight: {name}")

    if name.endswith(".qscale_weight"):
        suffix = "weight_scale_inv" if block_quant else "weight_scale"
        return name.removesuffix(".qscale_weight") + f".{suffix}"
    if name.endswith(".qscale_act"):
        return name.removesuffix(".qscale_act") + ".input_scale"
    return name


def mistral_large_4_modelopt_layers(quantized_layers: dict) -> dict:
    """Rename a ModelOpt ``quantized_layers`` map from checkpoint modules
    (``layers.1.attention.wq``, ``layers.1.experts``) to this model's modules."""
    mapped: dict = {}
    for name, info in quantized_layers.items():
        experts = _ROUTED_EXPERTS.fullmatch(name)
        if experts is not None:
            modules = [f"model.layers.{experts.group(1)}.mlp.experts"]
        else:
            weight = f"{name}.weight"
            for pattern, target in MISTRAL_LARGE_4_REMAPPING.items():
                if re.fullmatch(pattern, weight):
                    break
            else:
                raise ValueError(f"Unrecognized Mistral Large 4 ModelOpt layer: {name}")
            module = re.sub(pattern, target, weight).removesuffix(".weight")
            modules = [module]
            for shard, fused in _PACKED_SHARDS.items():
                if module.endswith(shard):
                    modules.append(module.removesuffix(shard) + fused)
        for module in modules:
            if mapped.setdefault(module, info) != info:
                raise ValueError(
                    f"ModelOpt layers fused into {module} use different "
                    f"quantization: {mapped[module]} and {info}"
                )
    return mapped


def _check_context_parallel_layout() -> None:
    parallel = get_parallel()
    if parallel.dcp_enabled and parallel.pp_size > 1:
        raise NotImplementedError(
            "Mistral Large 4 does not support decode context parallelism "
            "with pipeline parallelism."
        )
    if parallel.attn_cp_size <= 1:
        return
    # Zigzag writes the gathered KV inside the strategy and returns nothing,
    # so the DSA MLA forward has no KV to unpack.
    if parallel.cp_strategy != "interleave":
        raise NotImplementedError(
            "Mistral Large 4 prefill context parallelism requires "
            f"--cp-strategy interleave, got {parallel.cp_strategy!r}."
        )
    if parallel.enable_dsa_cache_layer_split:
        raise NotImplementedError(
            "Mistral Large 4 does not support --enable-dsa-cache-layer-split: "
            "its KV-sharing layers read another layer's cache."
        )
    if parallel.pp_size > 1:
        raise NotImplementedError(
            "Mistral Large 4 does not support prefill context parallelism "
            "with pipeline parallelism."
        )


class MistralLarge4ForCausalLM(DeepseekV3ForCausalLM):
    model_cls = MistralLarge4Model

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        if config.index_kv_dtype != "fp8":
            raise NotImplementedError(
                f"index_kv_dtype={config.index_kv_dtype!r} is not supported; "
                "the DSA indexer cache is FP8."
            )
        if is_hip():
            raise ValueError(
                "Mistral Large 4 is not supported on ROCm: its KV-sharing "
                "attention implements only the CUDA MLA path."
            )
        _check_context_parallel_layout()
        if isinstance(quant_config, ModelOptMixedPrecisionConfig):
            quant_config.quantized_layers = mistral_large_4_modelopt_layers(
                quant_config.quantized_layers
            )
        super().__init__(config, quant_config, prefix=prefix)
        self.logits_processor.final_logit_softcapping = config.softmax_tanh_gating

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded_names: set[str] = set()
        super().load_weights(self._remap_weights(weights, loaded_names))
        if self.model.lerope_alpha is not None:
            if _LEROPE_ALPHA not in loaded_names:
                raise ValueError(
                    "The config enables LeRoPE but the checkpoint has no lerope.alpha."
                )
            self._refresh_lerope()
        self._check_indexer_ssmax_positive()

    def _remap_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], loaded_names: set[str]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        kv_sources = kv_source_layer_ids(self.config)
        # Online requantization configs (e.g. nvfp4_online) still load the dense
        # layers of this block-FP8 checkpoint through the block-FP8 linear method.
        quant_config = self.quant_config
        fp8_checkpoint = isinstance(quant_config, Fp8Config) or getattr(
            quant_config, "is_checkpoint_fp8_serialized", False
        )
        block_quant = (
            fp8_checkpoint
            and getattr(quant_config, "weight_block_size", None) is not None
        )
        mixed_precision = isinstance(quant_config, ModelOptMixedPrecisionConfig)
        for name, tensor in weights:
            target = mistral_large_4_weight_name(
                name, kv_sources=kv_sources, block_quant=block_quant
            )
            if (
                mixed_precision
                and target is not None
                and target.endswith(".weight_scale")
                and quant_config.resolve_quant_algo(
                    target.removesuffix(".weight_scale")
                )
                in _BLOCK_FP8_ALGOS
            ):
                # ModelOpt stores block-FP8 scales as [out_blocks, 1, in_blocks, 1].
                target = target.removesuffix(".weight_scale") + ".weight_scale_inv"
                tensor = tensor.squeeze(-1).squeeze(1)
            if target is not None:
                loaded_names.add(target)
                yield target, tensor

    def _refresh_lerope(self) -> None:
        rotary_embs = {}
        for attn in self.model.local_attention_layers():
            for rotary_emb in (
                attn.rotary_emb,
                attn.indexer.rotary_emb if attn.indexer is not None else None,
            ):
                if rotary_emb is None or isinstance(
                    rotary_emb, IdentityRotaryEmbedding
                ):
                    continue
                if not isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
                    raise NotImplementedError(
                        f"LeRoPE does not support {type(rotary_emb).__name__}."
                    )
                rotary_embs[id(rotary_emb)] = rotary_emb
        for rotary_emb in rotary_embs.values():
            rotary_emb.set_lerope_alpha(self.model.lerope_alpha)

    def _check_indexer_ssmax_positive(self) -> None:
        log_max_position = math.log(self.config.max_position_embeddings)
        for attn in self.model.local_attention_layers():
            if attn.indexer is None or attn.indexer.ssmax_scaling_s is None:
                continue
            s = attn.indexer.ssmax_scaling_s
            b = attn.indexer.ssmax_scaling_b
            # The factor is affine in log(pos + 1), so its minimum is at an endpoint.
            min_factor = torch.minimum(b, b + log_max_position * s).min().item()
            if min_factor <= 0:
                raise ValueError(
                    f"Layer {attn.layer_id} indexer SSMax factor reaches {min_factor}; "
                    "folding it into the head gates requires a positive factor."
                )


EntryClass = MistralLarge4ForCausalLM
