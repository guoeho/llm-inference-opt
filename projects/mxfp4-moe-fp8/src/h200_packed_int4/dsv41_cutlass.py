# SPDX-License-Identifier: Apache-2.0
"""Opt-in DeepSeek V4.1 MXFP4 -> per-channel INT4 / FP8 CUTLASS MoE."""

import torch

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.w4a8 import (
    W4A8MoeBackend,
    make_w4a8_moe_kernel,
    make_w4a8_moe_quant_config,
    select_w4a8_moe_backend,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.utils import replace_parameter
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

logger = init_logger(__name__)

GROUP_SIZE = 128
MXFP4_BLOCK = 32

# The MXFP4 decode and per-channel scale search follow the MI325X packed INT4 adapter:
# Per-output-channel INT4 requantization with MSE clipping search.
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequant_mxfp4(weight: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    """Decode one [N,K/2] expert matrix and its [N,K/32] scale bytes."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=weight.device)
    weight = weight.view(torch.uint8)
    values = torch.stack((lut[(weight & 0xF).long()], lut[(weight >> 4).long()]), -1)
    scales = torch.exp2(scale_bytes.view(torch.uint8).float() - 127.0)
    blocks = values.reshape(*scales.shape, MXFP4_BLOCK)
    return (blocks * scales.unsqueeze(-1)).flatten(-2)


def quantize_int4_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the signed INT4 values and FP32 per-output-channel scales."""
    amax = weight.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_scale = amax / 7
    best_q = torch.clamp(torch.round(weight / best_scale), -7, 7)
    best_error = ((best_q * best_scale - weight) ** 2).sum(-1, keepdim=True)
    for ratio in CLIP_RATIOS[1:]:
        scale = amax * ratio / 7
        q = torch.clamp(torch.round(weight / scale), -7, 7)
        error = ((q * scale - weight) ** 2).sum(-1, keepdim=True)
        better = error < best_error
        best_q = torch.where(better, q, best_q)
        best_scale = torch.where(better, scale, best_scale)
        best_error = torch.minimum(error, best_error)
    return best_q.to(torch.int8), best_scale


def pack_signed_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack adjacent signed INT4 samples, low nibble first, into INT32."""
    nibbles = q.unflatten(-1, (-1, 8)).to(torch.int32) & 0xF
    shifts = torch.arange(0, 32, 4, device=q.device, dtype=torch.int32)
    return (nibbles << shifts).sum(-1, dtype=torch.int32)


def pack_cutlass_int4(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return ops.cutlass_encode_and_reorder_int4b_grouped(pack_signed_int4(q))


def pack_unit_group_scales(e: int, n: int, k: int, device) -> torch.Tensor:
    """CUTLASS takes [E,K/128,N] FP8 group scales, then FP32 channel scales."""
    scales = torch.ones((e, k // GROUP_SIZE, n), dtype=torch.float8_e4m3fn, device=device)
    return ops.cutlass_pack_scale_fp8(scales)


def _convert_experts(weight: torch.Tensor, scale: torch.Tensor):
    e, n, packed_k = weight.shape
    k = packed_k * 2
    packed = torch.empty((e, n, k // 8), device=weight.device, dtype=torch.int32)
    channel_scales = torch.empty((e, n, 1), device=weight.device, dtype=torch.float32)
    for expert in range(e):
        q, channel_scales[expert] = quantize_int4_per_channel(
            dequant_mxfp4(weight[expert], scale[expert])
        )
        packed[expert] = pack_signed_int4(q)
    shuffled, strides = ops.cutlass_encode_and_reorder_int4b_grouped(packed)
    return shuffled, channel_scales, strides


class DeepseekV41CutlassMoEMethod(Mxfp4MoEMethod):
    supports_pre_processed_weights = False
    supports_eplb = False

    def __init__(self, moe, unit_group_scales):
        FusedMoEMethodBase.__init__(self, moe)
        if moe.moe_backend != "cutlass":
            raise ValueError("dsv41_cutlass requires --moe-backend cutlass")
        if moe.moe_parallel_config.tp_size != 1:
            raise ValueError("dsv41_cutlass requires unsharded local expert weights (expert TP=1)")
        if moe.has_bias or moe.activation != MoEActivation.SILU or moe.swiglu_limit != 10.0:
            raise ValueError("dsv41_cutlass requires bias-free DeepSeek SiLU with SwiGLU clamp 10")
        self.weight_dtype = "mxfp4"
        self.mxfp4_backend = Mxfp4MoeBackend.NONE
        self.unit_group_scales = unit_group_scales
        self.w4a8_backend, self.experts_cls = select_w4a8_moe_backend(moe)
        if self.w4a8_backend != W4A8MoeBackend.CUTLASS:
            raise ValueError(f"Expected CUTLASS W4A8, selected {self.w4a8_backend}")

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition,
                            act_dtype, moe_parallel_config):
        dimensions = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if dimensions != (5120, 2304):
            raise ValueError(f"dsv41_cutlass expects D5120/I2304 local experts, got {dimensions}")
        return dimensions

    def process_weights_after_loading(self, layer):
        strides = []
        for name in ("w13", "w2"):
            weight_name = f"{name}_weight"
            scale_name = f"{name}_weight_scale"
            weight, channel_scales, matrix_strides = _convert_experts(
                getattr(layer, weight_name), getattr(layer, scale_name)
            )
            experts, outputs, packed_inputs = weight.shape
            group_scales = self.unit_group_scales(
                experts, outputs, packed_inputs * 8, weight.device
            )
            replace_parameter(layer, weight_name, weight)
            # Bind the original Parameter to shared storage. replace_parameter
            # may instead copy the packed scales into its checkpoint storage.
            getattr(layer, scale_name).data = group_scales
            replace_parameter(layer, f"{name}_weight_chan_scale", channel_scales)
            strides.append(matrix_strides)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_w4a8_moe_kernel(
            backend=self.w4a8_backend,
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            b_strides1=strides[0],
            b_strides2=strides[1],
            group_size=GROUP_SIZE,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = self.moe_kernel.fused_experts
        experts.keep_constants(layer)
        if experts.activation_config.clamp_limit != 10.0:
            raise RuntimeError("CUTLASS W4A8 did not retain the DeepSeek SwiGLU clamp")
        logger.info_once(
            "DeepSeek V4.1 CUTLASS W4A8 active: W13=%s, W2=%s, "
            "INT4 per-output-channel weights, FP8 per-token activations, SwiGLU clamp=%s",
            tuple(layer.w13_weight.shape), tuple(layer.w2_weight.shape),
            experts.activation_config.clamp_limit,
        )

    def get_fused_moe_quant_config(self, layer):
        return make_w4a8_moe_quant_config(
            backend=self.w4a8_backend,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            g1_alphas=layer.w13_weight_chan_scale,
            g2_alphas=layer.w2_weight_chan_scale,
            layer=layer,
        )


class DeepseekV41CutlassConfig(DeepseekV4FP8Config):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._packed_unit_scales = {}

    def unit_group_scales(self, experts, outputs, inputs, device):
        # Every group scale is exactly one. CUTLASS reads this buffer, so
        # layers with the same weight shape can share its packed storage.
        key = (experts, outputs, inputs, device)
        if key not in self._packed_unit_scales:
            self._packed_unit_scales[key] = pack_unit_group_scales(*key)
        return self._packed_unit_scales[key]

    def get_quant_method(self, layer, prefix):
        if (
            isinstance(layer, RoutedExperts)
            and layer.moe_config.num_experts == 384
            and self.expert_dtype == "fp4"
            and not self._is_nvfp4_expert_layer(prefix)
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )
        ):
            model_type = get_current_vllm_config().model_config.hf_config.model_type
            if model_type == "deepseek_v41":
                return DeepseekV41CutlassMoEMethod(layer.moe_config, self.unit_group_scales)
        return super().get_quant_method(layer, prefix)


def register():
    register_quantization_config("deepseek_v4_fp8")(DeepseekV41CutlassConfig)
