"""Unit tests verifying Mistral-Large-4 SM90 defaults, kill switches, and
``--enable-deterministic-inference`` / batch-invariant guards across PR1-PR5.

Tier 1 (CPU): fast configuration, kill-switch, and call-site guard checks.
Tier 2 (SM90 CUDA): bit-exact ``torch.equal`` batch-invariance checks when
``enable_batch_invariant_mode()`` is active.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups.mistral_large_4_hook import (
    MISTRAL_LARGE_4_SM90_ENV_DEFAULTS,
    MISTRAL_LARGE_4_SM90_KILL_SWITCHES,
    apply_mistral_large_4_env_defaults,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.batch_invariant_ops import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, override_platform, publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _is_sm90_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0)


def _resolve_ml4_hook(
    *,
    platform: str = "hopper",
    arch: str = "MistralLarge4ForCausalLM",
    env_out: dict | None = None,
    **options,
):
    inputs = dict(
        model_path="dummy",
        tp_size=8,
        speculative_algorithm="DSPARK",
        device="cuda",
    )
    inputs.update(options)
    args = ServerArgs(**inputs)
    args.model_path = "/local/mistral-large-4"
    hf = SimpleNamespace(architectures=[arch])
    with (
        patch.dict(os.environ),
        override_platform(
            is_cuda=platform != "amd",
            is_hip=platform == "amd",
            is_sm100=platform == "blackwell",
            is_sm90=platform == "hopper",
            is_blackwell=platform == "blackwell",
        ),
        patch(
            "sglang.srt.arg_groups.mistral_large_4_hook.get_config",
            return_value=hf,
        ),
    ):
        for field, _ in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
            os.environ.pop(field.name, None)
        os.environ.pop("NCCL_CUMEM_ENABLE", None)
        os.environ.pop("NCCL_NVLS_ENABLE", None)
        apply_mistral_large_4_env_defaults(args)
        if env_out is not None:
            env_out.update(os.environ)
    return resolving_view(args)


class TestMistralLarge4Sm90Hook:
    def test_sm90_launch_and_env_defaults_apply_and_respect_overrides(self):
        env_out: dict[str, str] = {}
        cfg = _resolve_ml4_hook(platform="hopper", env_out=env_out)

        assert cfg.kv_cache_dtype == "bfloat16"
        assert cfg.dsa_prefill_backend == "flashmla_sparse_q8"
        assert cfg.dsa_decode_backend == "fa3"
        assert cfg.speculative_draft_attention_backend == "fa3"
        assert cfg.speculative_dspark_lm_head_dtype == "fp8"

        for field, expected in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
            assert env_out.get(field.name) == str(expected)
        assert env_out.get("NCCL_CUMEM_ENABLE") == "1"
        assert env_out.get("NCCL_NVLS_ENABLE") == "1"

        explicit = _resolve_ml4_hook(
            platform="hopper",
            kv_cache_dtype="fp8_e4m3",
            dsa_prefill_backend="triton",
            dsa_decode_backend="triton",
            speculative_draft_attention_backend="flashinfer",
            speculative_dspark_lm_head_dtype="bfloat16",
        )
        assert explicit.kv_cache_dtype == "fp8_e4m3"
        assert explicit.dsa_prefill_backend == "triton"
        assert explicit.dsa_decode_backend == "triton"
        assert explicit.speculative_draft_attention_backend == "flashinfer"
        assert explicit.speculative_dspark_lm_head_dtype == "bfloat16"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"platform": "blackwell"},
            {"platform": "amd"},
            {"platform": "hopper", "arch": "LlamaForCausalLM"},
        ],
    )
    def test_non_sm90_and_other_models_stay_untouched(self, kwargs):
        env_out: dict[str, str] = {}
        cfg = _resolve_ml4_hook(env_out=env_out, **kwargs)
        assert cfg.kv_cache_dtype == "auto"
        assert cfg.dsa_prefill_backend is None
        assert cfg.dsa_decode_backend is None
        assert cfg.speculative_draft_attention_backend is None
        assert cfg.speculative_dspark_lm_head_dtype is None
        for field, _ in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
            assert field.name not in env_out

    def test_kill_switch_disables_launch_and_env_defaults(self):
        env_out: dict[str, str] = {}
        with envs.SGLANG_ENABLE_ML4_DSPARK_SM90_OPTS.override(False):
            cfg = _resolve_ml4_hook(platform="hopper", env_out=env_out)
        assert cfg.kv_cache_dtype == "auto"
        assert cfg.dsa_prefill_backend is None
        assert cfg.dsa_decode_backend is None
        for field, _ in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
            assert field.name not in env_out

    @pytest.mark.parametrize(
        "det_kwargs",
        [
            {"enable_deterministic_inference": True},
            {"rl_on_policy_target": "fsdp"},
        ],
    )
    def test_deterministic_inference_disables_all_five_sm90_kill_switches(
        self, det_kwargs
    ):
        """Deterministic inference (or an RL on-policy target) must disable all
        five non-batch-invariant SM90 fast-path switches, even if explicitly set
        to 1 in the caller's environment."""
        env_out: dict[str, str] = {}
        with patch.dict(
            os.environ,
            {field.name: "1" for field in MISTRAL_LARGE_4_SM90_KILL_SWITCHES},
        ):
            cfg = _resolve_ml4_hook(platform="hopper", env_out=env_out, **det_kwargs)

        for field in MISTRAL_LARGE_4_SM90_KILL_SWITCHES:
            assert env_out.get(field.name) == "False", (
                f"{field.name} was not disabled under {det_kwargs}"
            )
        assert cfg.dsa_prefill_backend is None
        assert cfg.dsa_decode_backend is None
        for field, _ in MISTRAL_LARGE_4_SM90_ENV_DEFAULTS:
            assert field.name not in env_out


class TestDirectDeterministicGuards:
    """Verify individual PR1-PR5 call-site guards disable cleanly under
    ``--enable-deterministic-inference`` / ``set_batch_invariant_mode(True)``
    and under each PR's kill switch."""

    def test_pr1_xdec_moe_guard(self):
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )

        method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
        layer = SimpleNamespace()
        publish(ServerArgs(model_path="dummy", device="cuda"), role="test")
        with get_context().override_server_args(enable_deterministic_inference=True):
            assert method._try_prepare_sm90_xdec(layer) is False
        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            envs.SGLANG_ENABLE_SM90_XDEC_MOE.override(False),
        ):
            assert method._try_prepare_sm90_xdec(layer) is False

    def test_pr3_comm_norm_fusion_guards(self):
        from sglang.srt.layers.communication.ml4_pull_ar_fusion import ML4PullArFusion
        from sglang.srt.layers.layernorm import _should_use_sm90_fp8_pre_quant
        from sglang.srt.models.mistral_large_4 import _uses_ml4_push_plane_fusion

        publish(ServerArgs(model_path="dummy", device="cuda"), role="test")
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            get_context().override_server_args(enable_deterministic_inference=True),
        ):
            assert ML4PullArFusion.create(hidden_size=6144, eps=1e-5) is None
            assert _uses_ml4_push_plane_fusion(6144) is False

        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            get_context().override_server_args(enable_deterministic_inference=False),
            envs.SGLANG_ENABLE_SM90_COMM_NORM_FUSION.override(False),
        ):
            assert ML4PullArFusion.create(hidden_size=6144, eps=1e-5) is None
            assert _uses_ml4_push_plane_fusion(6144) is False

        norm = SimpleNamespace(
            _enable_sm90_fp8_pre_quant=True,
            _sm90_fp8_pre_quant_min_tokens=1,
            fp32_residual=False,
            cast_x_before_out_mul=False,
        )
        dummy_x = torch.empty((16, 6144), dtype=torch.bfloat16)
        dummy_r = torch.empty((16, 6144), dtype=torch.bfloat16)
        dummy_w = torch.empty((6144,), dtype=torch.bfloat16)
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            get_context().override_server_args(enable_deterministic_inference=True),
        ):
            assert _should_use_sm90_fp8_pre_quant(norm, dummy_x, dummy_r, dummy_w) is False

    def test_pr4_gemm_micro_opt_guards(self):
        from sglang.srt.layers.quantization.fp8_utils import (
            _fp8_block_gemv_enabled,
            _fp8_block_gemv_fused_quant_enabled,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            _hopper_mla_bmm_enabled,
        )

        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.override(True),
            envs.SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS.override(True),
        ):
            with set_batch_invariant_mode(True):
                assert _fp8_block_gemv_enabled() is False
                assert _fp8_block_gemv_fused_quant_enabled() is False
                assert _hopper_mla_bmm_enabled() is False

            with envs.SGLANG_ENABLE_SM90_GEMM_MICRO_OPTS.override(False):
                assert _fp8_block_gemv_fused_quant_enabled() is False
                assert _hopper_mla_bmm_enabled() is False


@pytest.mark.skipif(not _is_sm90_cuda(), reason="Requires NVIDIA H200 / SM90 CUDA GPU")
class TestSm90BatchInvarianceRuntime:
    """Tier 2 (1x H200): verify bit-exact row-0 invariance across batch sizes
    when ``enable_batch_invariant_mode()`` + ``enable_deterministic_inference``
    are enabled."""

    def test_rmsnorm_and_topk_batch_invariant_under_deterministic_mode(self):
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        was_enabled = is_batch_invariant_mode_enabled()
        publish(ServerArgs(model_path="dummy", device="cuda"), role="test")
        enable_batch_invariant_mode()
        try:
            with get_context().override_server_args(enable_deterministic_inference=True):
                torch.manual_seed(42)
                device = torch.device("cuda")
                hidden_size = 6144
                max_m = 128

                # 1. RMSNorm + residual add (with SM90 FP8 pre-quant flag armed)
                norm = RMSNorm(hidden_size, eps=1e-5).to(device=device, dtype=torch.bfloat16)
                norm._enable_sm90_fp8_pre_quant = True
                norm._sm90_fp8_pre_quant_min_tokens = 1
                x_all = torch.randn((max_m, hidden_size), device=device, dtype=torch.bfloat16)
                r_all = torch.randn((max_m, hidden_size), device=device, dtype=torch.bfloat16)

                ref_out, ref_res = norm(x_all[:1].clone(), r_all[:1].clone())
                for m in (4, 16, 64, 128):
                    out_m, res_m = norm(x_all[:m].clone(), r_all[:m].clone())
                    assert torch.equal(out_m[0], ref_out[0]), f"RMSNorm mismatch at M={m}"
                    assert torch.equal(res_m[0], ref_res[0]), f"Residual mismatch at M={m}"

                # 2. 1-group softmax topk (Mistral Large 4 E=128, topk=4)
                logits_all = torch.randn((max_m, 128), device=device, dtype=torch.bfloat16)
                cfg = TopKConfig(top_k=4, renormalize=True, use_grouped_topk=False)
                ref_topk = select_experts(
                    hidden_states=x_all[:1],
                    router_logits=logits_all[:1],
                    topk_config=cfg,
                )
                for m in (4, 16, 64, 128):
                    topk_m = select_experts(
                        hidden_states=x_all[:m],
                        router_logits=logits_all[:m],
                        topk_config=cfg,
                    )
                    assert torch.equal(topk_m.topk_ids[0], ref_topk.topk_ids[0]), (
                        f"topk_ids mismatch at M={m}"
                    )
                    assert torch.equal(topk_m.topk_weights[0], ref_topk.topk_weights[0]), (
                        f"topk_weights mismatch at M={m}"
                    )
        finally:
            if not was_enabled:
                disable_batch_invariant_mode()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
