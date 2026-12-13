from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.model_config import is_pixtral_mistral_large_4
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_config
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

MISTRAL_LARGE_4_ARCHITECTURES = (
    "MistralLarge4ForCausalLM",
    "MistralLarge4ForConditionalGeneration",
)

# Per-PR SM90 kill switches disabled together under deterministic inference / RL
# on-policy targets because these SM90 fast paths are not batch-invariant.
MISTRAL_LARGE_4_SM90_KILL_SWITCHES = (
    envs.SGLANG_ENABLE_SM90_XDEC_MOE,
    envs.SGLANG_ENABLE_SM90_DSA_FAST_PATH,
    envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION,
    envs.SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS,
    envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS,
)

# Stock environment defaults verified for 8x H200 (SM90) Mistral-Large-4 serving;
# applied only when the user has not explicitly set the variable.
MISTRAL_LARGE_4_SM90_ENV_DEFAULTS = (
    (envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB, 131072),
    (envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MC_BLOCKS, 32),
    (envs.SGLANG_ENABLE_FP8_BLOCK_GEMV, True),
    (envs.SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION, True),
    (envs.SGLANG_OPT_DFLASH_TP_AUX_FC, True),
    (envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION, True),
)


def _mistral_large_4_arch_of(hf_config: Any) -> str | None:
    architectures = getattr(hf_config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    if arch in MISTRAL_LARGE_4_ARCHITECTURES:
        return arch
    if is_pixtral_mistral_large_4(hf_config):
        return "MistralLarge4ForCausalLM"
    return None


def apply_mistral_large_4_env_defaults(server_args: Any) -> None:
    """Mistral Large 4 SM90 launch and environment defaults; explicit values take precedence.

    Runs before handle_gpu_memory_settings and handle_deterministic_inference,
    matching apply_muse_spark_env_defaults.
    """
    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    if not get_platform().is_sm90:
        return

    config_kwargs = {}
    if cfg.decrypted_config_file and cfg.decrypted_config_file.strip():
        config_kwargs["_configuration_file"] = cfg.decrypted_config_file.strip()
    hf_config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.revision,
        model_config_parser=cfg.model_config_parser,
        **config_kwargs,
    )
    arch = _mistral_large_4_arch_of(hf_config)
    if arch is None:
        return

    # Runs before handle_deterministic_inference, which turns it on for RL targets.
    deterministic = (
        cfg.enable_deterministic_inference or cfg.rl_on_policy_target is not None
    )
    if deterministic:
        disabled = []
        for field in MISTRAL_LARGE_4_SM90_KILL_SWITCHES:
            if field.get():
                field.set(False)
                disabled.append(field.name)
        if disabled:
            logger.warning(
                "Disabled %s because deterministic inference is enabled: "
                "the %s SM90 fast paths are not batch-invariant.",
                ", ".join(disabled),
                arch,
            )
        return

    if not envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.get():
        return

    _apply_mistral_large_4_launch_defaults(server_args, arch=arch)

    applied = []
    for field, value in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
        if not field.is_set():
            field.set(value)
            applied.append(f"{field.name}={value}")

    if cfg.nnodes == 1 and cfg.tp_size > 1:
        for env_name in ("NCCL_CUMEM_ENABLE", "NCCL_NVLS_ENABLE"):
            if env_name not in os.environ:
                os.environ[env_name] = "1"
                applied.append(f"{env_name}=1")

    if applied:
        logger.info("%s SM90 environment defaults: %s", arch, " ".join(applied))


def _apply_mistral_large_4_launch_defaults(server_args: Any, *, arch: str) -> None:
    """Keep the minimal SM90 launch recipe equivalent to explicit, hardware-tuned flags."""
    cfg = resolving_view(server_args)
    defaults: dict[str, Any] = {}

    if cfg.kv_cache_dtype == "auto":
        defaults["kv_cache_dtype"] = "bfloat16"
    kv_cache_dtype = defaults.get("kv_cache_dtype", cfg.kv_cache_dtype)

    if kv_cache_dtype in ("bf16", "bfloat16"):
        if cfg.dsa_prefill_backend is None:
            defaults["dsa_prefill_backend"] = "flashmla_sparse_q8"
        if cfg.dsa_decode_backend is None:
            defaults["dsa_decode_backend"] = "fa3"

    if cfg.speculative_algorithm == "DSPARK":
        if cfg.speculative_draft_attention_backend is None:
            defaults["speculative_draft_attention_backend"] = "fa3"
        if cfg.speculative_dspark_lm_head_dtype is None:
            defaults["speculative_dspark_lm_head_dtype"] = "fp8"

    if defaults:
        declare_resolution(server_args, "mistral_large_4_launch_defaults", **defaults)
        logger.info("%s SM90 launch defaults: %s", arch, defaults)
