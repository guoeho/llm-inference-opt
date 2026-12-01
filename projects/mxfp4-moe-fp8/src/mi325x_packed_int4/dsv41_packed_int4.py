# SPDX-License-Identifier: Apache-2.0
"""MoE-only MXFP4 -> packed INT4 adapter for vLLM 0.34 / gfx942.

The native DeepseekV4FP8Config continues to handle every non-RoutedExperts layer.
Ordinary linear layers, sorting, and tuning tables remain on stock vLLM/AITER paths.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_kernel,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

logger = init_logger("vllm.dsv41_packed_int4")

QUANT_NAME = "deepseek_v4_fp8"
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
MXFP4_BLOCK = 32
_registered = False


def expert_tp_layout(tp_size: int) -> tuple[int, int]:
    """DSV41 logical/physical intermediate width for each expert TP shard."""
    if tp_size not in (1, 2, 4, 8):
        raise ValueError(f"This adapter supports MoE tp_size in (1, 2, 4, 8), got {tp_size}")
    logical = 2304 // tp_size
    # Match the native AITER_TRITON_MXFP4_BF16 baseline's physical width.
    return logical, ((logical + 255) // 256) * 256


def int4_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 [N,K] -> INT4 values in an int8 tensor and FP32 [N,1] scales."""
    amax = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_q = best_s = best_err = None
    for r in CLIP_RATIOS:
        s = amax * r / 7
        q = torch.clamp(torch.round(w / s), -7, 7)
        err = ((q * s - w) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_q, best_s, best_err = q, s, err
        else:
            better = err < best_err
            best_q = torch.where(better, q, best_q)
            best_s = torch.where(better, s, best_s)
            best_err = torch.minimum(err, best_err)
    return best_q.to(torch.int8), best_s


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """AITER's CK A8W4 shuffle, eight-INT4 packing and word rearrangement."""
    from aiter.int4_utils import (
        convert_int8_to_uint32_int4,
        rearrange_4bit_elements,
    )
    from aiter.ops.shuffle import shuffle_weight

    shuffled = shuffle_weight(q[None], (16, 16), use_int4=True)
    return rearrange_4bit_elements(convert_int8_to_uint32_int4(shuffled))[0]


def dequant_mxfp4(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """One expert: uint8 [N,K/2] + E8M0 [N,K/32] -> FP32 [N,K]."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=w.device)
    v = torch.stack(
        (lut[(w & 0xF).long()], lut[(w >> 4).long()]), dim=-1
    ).flatten(-2)
    n, k = v.shape
    return (
        v.view(n, k // MXFP4_BLOCK, MXFP4_BLOCK)
        * torch.exp2(scale.float() - 127)[..., None]
    ).view(n, k)


def requant_experts_int4(
    w: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint MXFP4 -> uint32 [E,N,K/8] and FP32 [E,N,1]."""
    e_count, n, k = w.shape[0], w.shape[1], w.shape[2] * 2
    packed = torch.empty((e_count, n, k // 8), dtype=torch.uint32, device=w.device)
    scales = torch.empty((e_count, n, 1), dtype=torch.float32, device=w.device)
    for expert in range(e_count):
        q, scales[expert] = int4_per_channel(dequant_mxfp4(w[expert], scale[expert]))
        packed[expert] = pack_int4(q)
    return packed, scales


class DSV41PackedInt4MoEMethod(Mxfp4MoEMethod):
    """Keep the native checkpoint loader; replace expert execution with A8W4."""

    supports_pre_processed_weights = False

    def __init__(self, moe):
        # Skip the MXFP4 backend oracle; inherit only checkpoint create_weights
        # and modular-kernel apply from the native Mxfp4MoEMethod.
        FusedMoEMethodBase.__init__(self, moe)
        expert_tp_layout(moe.moe_parallel_config.tp_size)
        if moe.has_bias:
            raise ValueError("This DSV41 adapter does not support expert bias")
        if moe.swiglu_limit is not None:
            if float(moe.swiglu_limit) != 10.0:
                raise ValueError(
                    "The compatibility CK epilogue requires swiglu_limit=10, "
                    f"got {moe.swiglu_limit}"
                )
            os.environ["AITER_MOE_CK_SILU_CLAMP"] = "1"

        self.weight_dtype = "mxfp4"
        self.mxfp4_backend = Mxfp4MoeBackend.NONE
        self.fp8_backend, self.experts_cls = select_fp8_moe_backend(
            config=moe,
            weight_key=kFp8StaticChannelSym,
            activation_key=kFp8DynamicTokenSym,
        )
        if self.fp8_backend != Fp8MoeBackend.AITER:
            raise ValueError(
                f"Expected AITER per-token/channel MoE; got {self.fp8_backend}"
            )

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype,
        moe_parallel_config,
    ):
        hidden_size, intermediate_size_per_partition = FusedMoEMethodBase.maybe_roundup_sizes(
            self, hidden_size, intermediate_size_per_partition, act_dtype,
            moe_parallel_config,
        )
        logical, physical = expert_tp_layout(moe_parallel_config.tp_size)
        if hidden_size != 5120 or intermediate_size_per_partition != logical:
            raise ValueError(
                "This adapter expects DSV41 D5120/I2304 expert shards; "
                f"got D={hidden_size}, I_local={intermediate_size_per_partition}, "
                f"tp_size={moe_parallel_config.tp_size}"
            )
        # The native Mxfp4MoEMethod allocates zero-filled weights at this size.
        # Its loader uses unpadded checkpoint offsets, and places gate/up in
        # separate padded halves; keep tp_shard_with_padding at its default.
        return hidden_size, physical

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        for name in ("w13", "w2"):
            w, scale = requant_experts_int4(
                getattr(layer, f"{name}_weight").data,
                getattr(layer, f"{name}_weight_scale").data,
            )
            replace_parameter(layer, f"{name}_weight", w)
            replace_parameter(layer, f"{name}_weight_scale", scale)
        # Leave is_shuffled unset: packed INT4 uses CK preshuffle_off modules.
        torch.cuda.empty_cache()
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        # The clamp compatibility patch forces the plain CK 2-stage branch.
        # That branch passes no n_pad_zeros/k_pad_zeros to either CK kernel:
        # zero-padded weights compute zero h tails over the full physical I.
        # Preserve the original config, including its logical load dimensions.
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            fp8_backend=self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)
        logger.info_once(
            "DSV41 Packed INT4 MoE loaded: %s; W13=%s %s, W2=%s %s; "
            "FP32 per-output-channel weight scales; per-token FP8 activations; "
            "swiglu_limit=%s; expert TP=%s, I logical=%s physical=%s",
            self.experts_cls.__name__,
            tuple(layer.w13_weight.shape), layer.w13_weight.dtype,
            tuple(layer.w2_weight.shape), layer.w2_weight.dtype,
            self.moe.swiglu_limit,
            self.moe.moe_parallel_config.tp_size,
            self.moe.intermediate_size_per_partition_unpadded,
            self.moe.intermediate_size_per_partition,
        )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig:
        # Native AiterFp8ChannelExperts uses this config for scales/activation
        # quantization, while AITER chooses A8W4 from the uint32 weight tensors.
        return fp8_w8a8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            per_act_token_quant=True,
            per_out_ch_quant=True,
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

    @property
    def supports_eplb(self) -> bool:
        return False


class DSV41PackedInt4Config(DeepseekV4FP8Config):
    """Use stock dispatch everywhere except the MXFP4 RoutedExperts method."""

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        if (
            is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )
            or self.expert_dtype != "fp4"
            or self._is_nvfp4_expert_layer(prefix)
        ):
            return super().get_quant_method(layer, prefix)
        # Intercept before the native MXFP4 oracle: its backend support does
        # not constrain the replacement modular CK A8W4 backend.
        logger.info_once(
            "DSV41 Packed INT4 dispatch matched MXFP4 RoutedExperts: %s; "
            "ordinary linear layers retain DeepseekV4FP8Config dispatch",
            prefix,
        )
        return DSV41PackedInt4MoEMethod(layer.moe_config)


def register() -> None:
    """vllm.general_plugins entry point, enabled only in the candidate container."""
    global _registered
    if _registered:
        return
    # Retain the native quant name and its override/validation behavior. A
    # separate name would be normalized back to deepseek_v4_fp8 by vLLM.
    register_quantization_config(QUANT_NAME)(DSV41PackedInt4Config)
    _registered = True
    logger.info(
        "DSV41 MoE-only adapter registered under %s: replace RoutedExperts with "
        "packed INT4/CK A8W4; ordinary linears unchanged; "
        "uses stock CK tile selection without external tuning CSV",
        QUANT_NAME,
    )
