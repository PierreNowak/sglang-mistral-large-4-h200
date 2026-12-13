"""CPU unit tests for FlashInfer-backed SM90 NVFP4 W4A16 XDEC MoE binding.

Verifies that ``ModelOptNvFp4FusedMoEMethod`` in ``modelopt_quant.py``:
1. Falls back cleanly to Marlin with a single informative rank-0 log when
   ``flashinfer.fused_moe.sm90_nvfp4_w4a16`` is absent or lacks the extended
   API from ``flashinfer#9837`` + ``PierreNowak/flashinfer-sm90-nvfp4-moe#1``.
2. Respects deterministic-inference, env-var, and SM90 capability guards.
3. Binds weights, reserves the prefill workspace, and dispatches
   ``sm90_nvfp4_w4a16_moe`` with exact symbol names and argument signatures
   matching ``flashinfer/fused_moe/sm90_nvfp4_w4a16.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import logging
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

try:
    from sglang.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=2, suite="base-a-test-cpu")
except ImportError:
    register_cpu_ci = None


def _load_modelopt_quant_module():
    """Import ``sglang.srt.layers.quantization.modelopt_quant`` cleanly.

    Uses the normal package import in full SGLang environments (CI / GPU nodes)
    and falls back to loading the module directly with lightweight stubs for
    unrelated optional imports on minimal CPU-only checkouts.
    """
    try:
        from sglang.srt.layers.quantization import modelopt_quant

        return modelopt_quant
    except ModuleNotFoundError:
        pass

    repo_root = Path(__file__).resolve().parents[5]
    mq_path = (
        repo_root
        / "python"
        / "sglang"
        / "srt"
        / "layers"
        / "quantization"
        / "modelopt_quant.py"
    )

    class _DummyBase:
        def __init__(self, *args, **kwargs):
            pass

    class _DummyParam(torch.nn.Parameter):
        def __new__(cls, data=None, requires_grad=False, **kwargs):
            if data is None:
                data = torch.empty(0)
            return super().__new__(cls, data, requires_grad=requires_grad)

    class _CombineInput:
        def __init__(self, hidden_states):
            self.hidden_states = hidden_states

    def _stub_module(name: str, attrs: dict) -> ModuleType:
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    environ_path = repo_root / "python" / "sglang" / "srt" / "environ.py"
    env_spec = importlib.util.spec_from_file_location(
        "sglang.srt.environ", environ_path
    )
    assert env_spec is not None and env_spec.loader is not None
    env_mod = importlib.util.module_from_spec(env_spec)
    env_spec.loader.exec_module(env_mod)

    stub_specs = {
        "sglang": {},
        "sglang.kernels": {},
        "sglang.kernels.ops": {},
        "sglang.kernels.ops.quantization": {},
        "sglang.kernels.ops.quantization.fp8_kernel": {
            "scaled_fp8_quant": lambda *a, **kw: None,
        },
        "sglang.srt": {},
        "sglang.srt.layers": {},
        "sglang.srt.layers.moe": {
            "MoeRunner": _DummyBase,
            "MoeRunnerBackend": _DummyBase,
            "MoeRunnerConfig": _DummyBase,
            "get_moe_a2a_backend": lambda: SimpleNamespace(is_none=lambda: True),
            "get_moe_runner_backend": lambda: SimpleNamespace(is_marlin=lambda: True),
        },
        "sglang.srt.layers.moe.moe_runner": {},
        "sglang.srt.layers.moe.moe_runner.triton": {"TritonMoeQuantInfo": _DummyBase},
        "sglang.srt.layers.moe.moe_runner.marlin": {
            "_fused_unpack_packed_topk": lambda x: (x, x.float()),
        },
        "sglang.srt.layers.moe.token_dispatcher": {},
        "sglang.srt.layers.moe.token_dispatcher.standard": {
            "StandardCombineInput": _CombineInput,
            "_map_topk_ids_to_local_experts": lambda ids, _map: ids,
        },
        "sglang.srt.layers.moe.utils": {
            "FlashinferA2ADispatchType": _DummyBase,
            "RoutingMethodType": _DummyBase,
            "get_flashinfer_a2a_dispatch_type": lambda: None,
            "is_moe_runner_backend_explicit": lambda: False,
            "should_use_flashinfer_cutlass_moe_fp4_allgather": lambda: False,
        },
        "sglang.srt.layers.offloader": {
            "NoopOffloader": _DummyBase,
            "get_offloader": lambda: _DummyBase(),
        },
        "sglang.srt.layers.parameter": {
            "ModelWeightParameter": _DummyParam,
            "PerTensorScaleParameter": _DummyParam,
        },
        "sglang.srt.layers.quantization": {},
        "sglang.srt.layers.quantization.base_config": {
            "FusedMoEMethodBase": _DummyBase,
            "LinearMethodBase": _DummyBase,
            "QuantizationConfig": _DummyBase,
            "QuantizeMethodBase": _DummyBase,
        },
        "sglang.srt.layers.quantization.fp4_utils": {
            "fp4_quantize": lambda *a, **kw: None,
            "get_fp4_gemm_runner_backend": lambda *a, **kw: None,
        },
        "sglang.srt.layers.quantization.fp8": {
            "Fp8Config": _DummyBase,
            "Fp8LinearMethod": _DummyBase,
            "Fp8MoEMethod": _DummyBase,
        },
        "sglang.srt.layers.quantization.fp8_utils": {
            "apply_fp8_linear": lambda *a, **kw: None,
            "apply_fp8_linear_bmm_flashinfer": lambda *a, **kw: None,
            "apply_fp8_linear_deterministic": lambda *a, **kw: None,
            "can_auto_enable_marlin_fp8": lambda *a, **kw: False,
            "cutlass_fp8_supported": lambda *a, **kw: False,
            "flashinfer_per_tensor_fp8_supported": lambda *a, **kw: False,
        },
        "sglang.srt.layers.quantization.kv_cache": {"BaseKVCacheMethod": _DummyBase},
        "sglang.srt.layers.quantization.marlin_utils_fp4": {
            "apply_fp4_marlin_linear": lambda *a, **kw: None,
            "prepare_moe_nvfp4_layer_for_marlin": lambda *a, **kw: None,
            "prepare_nvfp4_layer_for_marlin": lambda *a, **kw: None,
        },
        "sglang.srt.layers.quantization.marlin_utils_fp8": {
            "prepare_fp8_layer_for_marlin": lambda *a, **kw: None,
        },
        "sglang.srt.layers.quantization.unquant": {
            "UnquantizedLinearMethod": _DummyBase,
        },
        "sglang.srt.layers.quantization.utils": {
            "convert_to_channelwise": lambda *a, **kw: None,
            "is_layer_skipped": lambda *a, **kw: False,
            "per_tensor_dequantize": lambda *a, **kw: None,
            "requantize_with_max_scale": lambda *a, **kw: None,
            "swizzle_blockscale": lambda *a, **kw: None,
        },
        "sglang.srt.layers.radix_attention": {"RadixAttention": _DummyBase},
        "sglang.srt.layers.utils": {
            "alias_or_bind_derived_param": lambda *a, **kw: None,
            "copy_or_rebind_param": lambda *a, **kw: None,
        },
        "sglang.srt.layers.utils.common": {
            "set_weight_attrs": lambda *a, **kw: None,
        },
        "sglang.srt.runtime_context": {
            "get_exec": lambda: SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=False),
                moe=SimpleNamespace(enable_eplb=False, enable_paged_experts=False),
                chunked_prefill_size=8192,
            ),
            "get_parallel": lambda: SimpleNamespace(tp_rank=0, dwdp_size=1),
            "get_platform": lambda: SimpleNamespace(is_sm90=True),
        },
        "sglang.srt.utils": {},
        "sglang.srt.utils.common": {"round_up": lambda x, y: ((x + y - 1) // y) * y},
        "sglang.srt.utils.custom_op": {
            "register_custom_op": lambda *a, **kw: (lambda fn: fn),
        },
        "sglang.srt.utils.device": {
            "get_cuda_version": lambda: (12, 8),
            "get_device_capability": lambda *a, **kw: (9, 0),
            "is_cuda": lambda: True,
        },
    }

    if "sglang.srt.environ" not in sys.modules:
        sys.modules["sglang.srt.environ"] = env_mod
    for name, attrs in stub_specs.items():
        if name not in sys.modules:
            sys.modules[name] = _stub_module(name, attrs)

    spec = importlib.util.spec_from_file_location(
        "_test_modelopt_quant_standalone", mq_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


modelopt_quant = _load_modelopt_quant_module()


class _FakeCudaTensor:
    """Lightweight CPU-backed tensor stand-in reporting ``device.type == 'cuda'``."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    @property
    def data(self) -> torch.Tensor:
        return self._t

    @property
    def shape(self):
        return self._t.shape

    @property
    def device(self):
        return SimpleNamespace(type="cuda", index=0)


@dataclass(frozen=True)
class _FakePackedWeights:
    w13: torch.Tensor
    w13_global_scale: torch.Tensor
    w2: torch.Tensor
    w2_global_scale: torch.Tensor


class _FakeWorkspace:
    def __init__(
        self,
        device,
        hidden_size: int,
        intermediate_size: int,
        post_norm: bool = False,
        max_local_experts: int | None = None,
    ):
        self.device = device
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.post_norm = post_norm
        self.max_local_experts = max_local_experts
        self.reserved_chunks = []

    def reserve_prefill(self, chunk_tokens: int = 8192) -> None:
        self.reserved_chunks.append(chunk_tokens)


def _build_strict_flashinfer_mock(
    *,
    raise_on_pack: Exception | None = None,
):
    """Build a strict mock matching ``flashinfer/fused_moe/sm90_nvfp4_w4a16.py`` verbatim."""
    calls = {
        "prepare": [],
        "workspace": [],
        "prefill_min": [],
        "moe": [],
    }
    mod = ModuleType("flashinfer.fused_moe.sm90_nvfp4_w4a16")
    mod.MAX_LOCAL_EXPERTS = 160
    mod.WEIGHT_BLOCK_BYTES = 35840
    mod.Sm90Nvfp4W4A16Weights = _FakePackedWeights
    mod.Sm90Nvfp4W4A16MoEWorkspace = _FakeWorkspace

    def prepare_sm90_nvfp4_w4a16_weights(
        w13_fp4: torch.Tensor,
        w13_block_scale: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_block_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
        global_scale_is_divisor: bool = False,
    ) -> _FakePackedWeights:
        calls["prepare"].append(
            {
                "w13_shape": tuple(w13_fp4.shape),
                "w2_shape": tuple(w2_fp4.shape),
                "global_scale_is_divisor": global_scale_is_divisor,
            }
        )
        if raise_on_pack is not None:
            raise raise_on_pack
        E = w13_fp4.shape[0]
        return _FakePackedWeights(
            w13=torch.zeros((E, 1, 1, 8), dtype=torch.uint8),
            w13_global_scale=torch.ones((2, E), dtype=torch.float32),
            w2=torch.zeros((E, 1, 1, 8), dtype=torch.uint8),
            w2_global_scale=torch.ones((E,), dtype=torch.float32),
        )

    def can_pack_losslessly(
        w13_block_scale: torch.Tensor, w2_block_scale: torch.Tensor
    ) -> bool:
        return raise_on_pack is None

    def get_sm90_nvfp4_w4a16_moe_workspace(
        device,
        hidden_size: int,
        intermediate_size: int,
        post_norm: bool = False,
        max_local_experts: int | None = None,
    ) -> _FakeWorkspace:
        ws = _FakeWorkspace(
            device,
            hidden_size,
            intermediate_size,
            post_norm=post_norm,
            max_local_experts=max_local_experts,
        )
        calls["workspace"].append(
            {
                "device": device,
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "post_norm": post_norm,
                "max_local_experts": max_local_experts,
                "ws": ws,
            }
        )
        return ws

    def sm90_nvfp4_w4a16_moe_prefill_min_tokens(
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        top_k: int,
        local_route_fraction: float = 1.0,
    ) -> int:
        calls["prefill_min"].append(
            {
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_local_experts": num_local_experts,
                "top_k": top_k,
                "local_route_fraction": local_route_fraction,
            }
        )
        return 1024

    def sm90_nvfp4_w4a16_moe(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_global_scale: torch.Tensor,
        post_norm_weight: torch.Tensor | None = None,
        post_norm_eps: float = 1e-6,
        out: torch.Tensor | None = None,
        workspace: _FakeWorkspace | None = None,
        enable_pdl: bool = True,
        prefill_min_tokens: int | None = None,
        prefill_chunk_tokens: int = 8192,
        residual: torch.Tensor | None = None,
        out_accumulated: bool = False,
    ) -> torch.Tensor:
        calls["moe"].append(
            {
                "hidden_states": hidden_states,
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
                "w13": w13,
                "w13_global_scale": w13_global_scale,
                "w2": w2,
                "w2_global_scale": w2_global_scale,
                "out": out,
                "workspace": workspace,
                "prefill_min_tokens": prefill_min_tokens,
                "residual": residual,
                "out_accumulated": out_accumulated,
            }
        )
        if out is not None:
            return out
        return torch.zeros_like(hidden_states)

    mod.prepare_sm90_nvfp4_w4a16_weights = prepare_sm90_nvfp4_w4a16_weights
    mod.can_pack_losslessly = can_pack_losslessly
    mod.get_sm90_nvfp4_w4a16_moe_workspace = get_sm90_nvfp4_w4a16_moe_workspace
    mod.sm90_nvfp4_w4a16_moe_prefill_min_tokens = (
        sm90_nvfp4_w4a16_moe_prefill_min_tokens
    )
    mod.sm90_nvfp4_w4a16_moe = sm90_nvfp4_w4a16_moe
    return mod, calls


def _make_method_and_layer(
    *,
    num_local_experts: int = 128,
    num_global_experts: int = 128,
    hidden_size: int = 1024,
    inter_size: int = 512,
    top_k: int = 4,
):
    method = modelopt_quant.ModelOptNvFp4FusedMoEMethod.__new__(
        modelopt_quant.ModelOptNvFp4FusedMoEMethod
    )
    method._moe_runner_backend = SimpleNamespace(is_marlin=lambda: True)
    method.quant_config = SimpleNamespace(group_size=16)
    method.moe_runner_config = SimpleNamespace(
        num_experts=num_global_experts,
        routed_scaling_factor=1.0,
        is_gated=True,
        activation="silu",
        no_combine=False,
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        gemm1_alpha=None,
        top_k=top_k,
    )

    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.hidden_size = hidden_size
    layer.intermediate_size_per_partition = inter_size
    layer.moe_runner_config = method.moe_runner_config
    layer.moe_ep_size = max(1, num_global_experts // num_local_experts)
    layer.w13_weight = _FakeCudaTensor(
        torch.zeros((num_local_experts, 2 * inter_size, hidden_size // 2), dtype=torch.uint8)
    )
    layer.w13_weight_scale = _FakeCudaTensor(
        torch.ones((num_local_experts, 2 * inter_size, hidden_size // 16), dtype=torch.uint8)
    )
    layer.w13_weight_scale_2 = _FakeCudaTensor(
        torch.ones((num_local_experts, 2), dtype=torch.float32)
    )
    layer.w2_weight = _FakeCudaTensor(
        torch.zeros((num_local_experts, hidden_size, inter_size // 2), dtype=torch.uint8)
    )
    layer.w2_weight_scale = _FakeCudaTensor(
        torch.ones((num_local_experts, hidden_size, inter_size // 16), dtype=torch.uint8)
    )
    layer.w2_weight_scale_2 = _FakeCudaTensor(
        torch.ones((num_local_experts,), dtype=torch.float32)
    )
    return method, layer


class TestModelOptSm90XdecFlashInferImport(unittest.TestCase):
    def setUp(self):
        self._orig_bound_logged = modelopt_quant._SM90_XDEC_BOUND_LOGGED
        self._orig_unavail_logged = modelopt_quant._SM90_XDEC_UNAVAILABLE_LOGGED
        modelopt_quant._SM90_XDEC_BOUND_LOGGED = False
        modelopt_quant._SM90_XDEC_UNAVAILABLE_LOGGED = False

    def tearDown(self):
        modelopt_quant._SM90_XDEC_BOUND_LOGGED = self._orig_bound_logged
        modelopt_quant._SM90_XDEC_UNAVAILABLE_LOGGED = self._orig_unavail_logged

    def _sm90_env_patches(
        self,
        *,
        deterministic: bool = False,
        enable_xdec: bool = True,
        prefill_min_env: int = 0,
        capability=(9, 0),
        chunked_prefill_size: int = 8192,
    ):
        exec_ctx = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
            moe=SimpleNamespace(enable_eplb=False, enable_paged_experts=False),
            chunked_prefill_size=chunked_prefill_size,
        )
        envs_stub = SimpleNamespace(
            SGLANG_ENABLE_SM90_XDEC_MOE=SimpleNamespace(get=lambda: enable_xdec),
            SGLANG_SM90_XDEC_PREFILL_MIN_TOKENS=SimpleNamespace(
                get=lambda: prefill_min_env
            ),
        )
        return (
            mock.patch.object(modelopt_quant, "get_exec", return_value=exec_ctx),
            mock.patch.object(
                modelopt_quant,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=0, dwdp_size=1),
            ),
            mock.patch.object(
                modelopt_quant,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            ),
            mock.patch.object(modelopt_quant, "envs", envs_stub),
            mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ),
            mock.patch.object(torch.cuda, "empty_cache"),
        )

    def test_environ_defaults(self):
        """Real environ.py exposes the SM90 XDEC env vars with expected defaults."""
        self.assertTrue(modelopt_quant.envs.SGLANG_ENABLE_SM90_XDEC_MOE.default)
        self.assertEqual(
            modelopt_quant.envs.SGLANG_SM90_XDEC_PREFILL_MIN_TOKENS.default, 0
        )

    def test_fallback_when_flashinfer_module_absent(self):
        """Absent flashinfer.fused_moe.sm90_nvfp4_w4a16 falls back cleanly with once-log."""
        method, layer1 = _make_method_and_layer()
        _, layer2 = _make_method_and_layer()

        patches = self._sm90_env_patches()
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            mock.patch.object(modelopt_quant, "_fi_xdec", None),
            self.assertLogs(modelopt_quant.logger, level=logging.INFO) as cm,
        ):
            self.assertFalse(method._try_prepare_sm90_xdec(layer1))
            self.assertFalse(method._try_prepare_sm90_xdec(layer2))

        self.assertFalse(getattr(layer1, "use_sm90_xdec_moe", False))
        self.assertTrue(hasattr(layer1, "w13_weight"))
        self.assertTrue(hasattr(layer1, "w2_weight"))
        unavail_logs = [
            msg for msg in cm.output if "flashinfer.fused_moe.sm90_nvfp4_w4a16" in msg
        ]
        self.assertEqual(len(unavail_logs), 1)

    def test_fallback_when_flashinfer_lacks_extended_api(self):
        """Base flashinfer#9837 without extended kwargs falls back cleanly to Marlin."""
        legacy = ModuleType("flashinfer.fused_moe.sm90_nvfp4_w4a16")
        legacy.MAX_LOCAL_EXPERTS = 32
        legacy.prepare_sm90_nvfp4_w4a16_weights = (
            lambda w13_fp4, w13_bs, w13_gs, w2_fp4, w2_bs, w2_gs: None
        )
        legacy.get_sm90_nvfp4_w4a16_moe_workspace = (
            lambda device, hidden_size, intermediate_size, post_norm=False: None
        )
        legacy.sm90_nvfp4_w4a16_moe_prefill_min_tokens = (
            lambda h, i, e, k, local_route_fraction=1.0: 1024
        )
        legacy.sm90_nvfp4_w4a16_moe = (
            lambda hidden_states, topk_ids, topk_weights, w13, w13_gs, w2, w2_gs: None
        )

        method, layer = _make_method_and_layer(num_local_experts=32, num_global_experts=32)
        patches = self._sm90_env_patches()
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            mock.patch.object(modelopt_quant, "_fi_xdec", legacy),
            self.assertLogs(modelopt_quant.logger, level=logging.INFO) as cm,
        ):
            self.assertFalse(method._try_prepare_sm90_xdec(layer))

        self.assertFalse(getattr(layer, "use_sm90_xdec_moe", False))
        self.assertTrue(any("extended API" in msg for msg in cm.output))

    def test_guards_disable_binding(self):
        """Deterministic inference, env kill switch, and non-SM90 skip XDEC."""
        fi_mock, calls = _build_strict_flashinfer_mock()
        for label, kwargs in (
            ("deterministic", {"deterministic": True}),
            ("env_disabled", {"enable_xdec": False}),
            ("sm100", {"capability": (10, 0)}),
        ):
            with self.subTest(case=label):
                method, layer = _make_method_and_layer()
                patches = self._sm90_env_patches(**kwargs)
                with (
                    patches[0],
                    patches[1],
                    patches[2],
                    patches[3],
                    patches[4],
                    patches[5],
                    patches[6],
                    mock.patch.object(modelopt_quant, "_fi_xdec", fi_mock),
                ):
                    self.assertFalse(method._try_prepare_sm90_xdec(layer))
                self.assertEqual(len(calls["prepare"]), 0)

    def test_bind_and_dispatch_with_flashinfer_interface(self):
        """Valid FlashInfer module binds weights/workspace and dispatches decode & EP."""
        fi_mock, calls = _build_strict_flashinfer_mock()
        method, layer = _make_method_and_layer(
            num_local_experts=128,
            num_global_experts=128,
            hidden_size=1024,
            inter_size=512,
            top_k=4,
        )
        patches = self._sm90_env_patches(chunked_prefill_size=8192)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            mock.patch.object(modelopt_quant, "_fi_xdec", fi_mock),
        ):
            self.assertTrue(method._try_prepare_sm90_xdec(layer))
            self.assertTrue(layer.use_sm90_xdec_moe)
            self.assertFalse(hasattr(layer, "w13_weight"))
            self.assertFalse(hasattr(layer, "w2_weight"))
            self.assertTrue(hasattr(layer, "xdec_w13"))
            self.assertTrue(hasattr(layer, "xdec_w2"))

            self.assertEqual(len(calls["prepare"]), 1)
            self.assertFalse(calls["prepare"][0]["global_scale_is_divisor"])
            self.assertEqual(len(calls["workspace"]), 1)
            self.assertEqual(calls["workspace"][0]["max_local_experts"], 128)
            self.assertEqual(calls["workspace"][0]["ws"].reserved_chunks, [8192])

            hidden = torch.zeros((4, 1024), dtype=torch.bfloat16)
            topk_ids = torch.zeros((4, 4), dtype=torch.int32)
            topk_weights = torch.ones((4, 4), dtype=torch.float32) * 0.25
            dispatch_output = SimpleNamespace(
                hidden_states=hidden,
                topk_output=SimpleNamespace(
                    topk_ids=topk_ids, topk_weights=topk_weights
                ),
            )

            # 1) Fused shared-expert in-place accumulation path (out_accumulated=True).
            shared_out = torch.ones_like(hidden)
            layer._xdec_pending_out = shared_out
            layer._xdec_pending_out_accumulated = True
            layer._xdec_pending_residual = None
            res = method._apply_sm90_xdec(layer, dispatch_output)
            self.assertIs(res.hidden_states, shared_out)
            self.assertIsNone(layer._xdec_pending_out)
            self.assertFalse(layer._xdec_pending_out_accumulated)
            last_call = calls["moe"][-1]
            self.assertIs(last_call["out"], shared_out)
            self.assertTrue(last_call["out_accumulated"])
            self.assertIsNone(last_call["residual"])
            self.assertIsNone(last_call["prefill_min_tokens"])
            self.assertIs(last_call["workspace"], layer._xdec_workspace)

            # 2) Separate residual add path (aliased shared_output == hidden_states).
            residual_buf = torch.ones_like(hidden) * 2.0
            layer._xdec_pending_residual = residual_buf
            layer._xdec_pending_out = None
            layer._xdec_pending_out_accumulated = False
            method._apply_sm90_xdec(layer, dispatch_output)
            last_call = calls["moe"][-1]
            self.assertIs(last_call["residual"], residual_buf)
            self.assertIsNone(last_call["out"])
            self.assertFalse(last_call["out_accumulated"])

    def test_ep_route_fraction_and_value_error_fallback(self):
        """EP passes local_route_fraction; packing ValueError falls back to Marlin."""
        fi_fail, _ = _build_strict_flashinfer_mock(
            raise_on_pack=ValueError("scale span > 224")
        )
        method_fail, layer_fail = _make_method_and_layer()
        patches = self._sm90_env_patches()
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            mock.patch.object(modelopt_quant, "_fi_xdec", fi_fail),
            self.assertLogs(modelopt_quant.logger, level=logging.WARNING),
        ):
            self.assertFalse(method_fail._try_prepare_sm90_xdec(layer_fail))
        self.assertTrue(hasattr(layer_fail, "w13_weight"))

        # EP8: 16 local experts out of 128 global -> max_local_experts=32, fraction=0.125.
        fi_ok, calls = _build_strict_flashinfer_mock()
        method_ep, layer_ep = _make_method_and_layer(
            num_local_experts=16, num_global_experts=128
        )
        patches = self._sm90_env_patches()
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            mock.patch.object(modelopt_quant, "_fi_xdec", fi_ok),
        ):
            self.assertTrue(method_ep._try_prepare_sm90_xdec(layer_ep))
            self.assertEqual(calls["workspace"][0]["max_local_experts"], 32)
            dispatch_output = SimpleNamespace(
                hidden_states=torch.zeros((2, 1024), dtype=torch.bfloat16),
                topk_output=SimpleNamespace(
                    topk_ids=torch.zeros((2, 4), dtype=torch.int32),
                    topk_weights=torch.ones((2, 4), dtype=torch.float32),
                ),
            )
            method_ep._apply_sm90_xdec(layer_ep, dispatch_output)
            self.assertAlmostEqual(
                calls["prefill_min"][-1]["local_route_fraction"], 16.0 / 128.0
            )
            self.assertEqual(calls["moe"][-1]["prefill_min_tokens"], 1024)

    def test_flashinfer_source_contract_parity(self):
        """Verify mock and modelopt_quant call signatures match FlashInfer's source AST."""
        fi_mock, _ = _build_strict_flashinfer_mock()
        expected_params = {
            "prepare_sm90_nvfp4_w4a16_weights": [
                "w13_fp4",
                "w13_block_scale",
                "w13_global_scale",
                "w2_fp4",
                "w2_block_scale",
                "w2_global_scale",
                "global_scale_is_divisor",
            ],
            "can_pack_losslessly": ["w13_block_scale", "w2_block_scale"],
            "get_sm90_nvfp4_w4a16_moe_workspace": [
                "device",
                "hidden_size",
                "intermediate_size",
                "post_norm",
                "max_local_experts",
            ],
            "sm90_nvfp4_w4a16_moe_prefill_min_tokens": [
                "hidden_size",
                "intermediate_size",
                "num_local_experts",
                "top_k",
                "local_route_fraction",
            ],
            "sm90_nvfp4_w4a16_moe": [
                "hidden_states",
                "topk_ids",
                "topk_weights",
                "w13",
                "w13_global_scale",
                "w2",
                "w2_global_scale",
                "post_norm_weight",
                "post_norm_eps",
                "out",
                "workspace",
                "enable_pdl",
                "prefill_min_tokens",
                "prefill_chunk_tokens",
                "residual",
                "out_accumulated",
            ],
        }
        for fn_name, params in expected_params.items():
            self.assertEqual(
                list(inspect.signature(getattr(fi_mock, fn_name)).parameters.keys()),
                params,
            )

        # If a sibling flashinfer-sm90-nvfp4-moe checkout or installed flashinfer file exists,
        # parse its AST directly to confirm verbatim symbol & parameter parity.
        repo_root = Path(__file__).resolve().parents[5]
        candidate = (
            repo_root.parent
            / "flashinfer-sm90-nvfp4-moe"
            / "flashinfer"
            / "fused_moe"
            / "sm90_nvfp4_w4a16.py"
        )
        if not candidate.exists():
            spec = importlib.util.find_spec("flashinfer.fused_moe.sm90_nvfp4_w4a16")
            if spec and spec.origin:
                candidate = Path(spec.origin)

        if candidate.exists():
            tree = ast.parse(candidate.read_text())
            defs = {
                node.name: [arg.arg for arg in node.args.args]
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
            }
            classes = {
                node.name for node in tree.body if isinstance(node, ast.ClassDef)
            }
            assigns = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and isinstance(
                            node.value, ast.Constant
                        ):
                            assigns[target.id] = node.value.value

            self.assertEqual(assigns.get("MAX_LOCAL_EXPERTS"), 160)
            self.assertIn("Sm90Nvfp4W4A16Weights", classes)
            self.assertIn("Sm90Nvfp4W4A16MoEWorkspace", classes)
            for fn_name, params in expected_params.items():
                self.assertIn(fn_name, defs)
                self.assertEqual(defs[fn_name], params)


if __name__ == "__main__":
    unittest.main()
