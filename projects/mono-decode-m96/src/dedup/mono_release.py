"""Remove the conventional-path originals after fully validating the Mono copies."""

import csv
import gc
import json
import logging
import os
from pathlib import Path
import time

import torch


logger = logging.getLogger(__name__)
GIB = 1 << 30


def _plan_layer(layer, name):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import weight_mx_scale
    from vllm.models.deepseek_v41.amd.mono_decode import ATTN_LINEARS_942

    mono = layer.mono
    if mono is None or mono.ffn_only or mono.draft or mono.experts != 384:
        raise RuntimeError(f"{name} does not have a whole 384-expert Mono layer")
    if getattr(mono, "originals_released", False):
        raise RuntimeError(f"{name} already released its originals")
    if layer.attn.kv_cache_dtype != "fp8_ds_mla":
        raise RuntimeError(f"{name} requires fp8_ds_mla KV for Mono-only decode")

    weights = mono.weights(layer)  # validate all actual kernel inputs before release
    experts = layer.ffn.experts.routed_experts
    method = experts.quant_method
    if method.mxfp4_backend.name != "AITER_TRITON_MXFP4_BF16":
        raise RuntimeError(f"{name} has an unaudited backend {method.mxfp4_backend}")
    if hasattr(experts, "w13_weight_scale") or hasattr(experts, "w2_weight_scale"):
        raise RuntimeError(f"{name} has unexpected registered routed weight scales")

    plan = []
    for projection, weight_copy, scale_copy in (
        ("w13", weights.w13, weights.w13_s), ("w2", weights.w2, weights.w2_s),
    ):
        weight = getattr(experts, f"{projection}_weight").storage.data
        precision = getattr(method, f"{projection}_precision_config")
        scale = weight_mx_scale(precision).storage.data
        plan.append(("routed_mxfp4_weight", f"{projection}_weight", weight, weight_copy))
        plan.append(("routed_e8m0_scale", f"{projection}_weight_scale", scale, scale_copy))

    linears = [(f"attn.{key}", getattr(layer.attn, key)) for key in ATTN_LINEARS_942]
    shared = layer.ffn.shared_experts
    linears.extend([
        ("ffn.shared_experts.gate_up_proj", shared.gate_up_proj),
        ("ffn.shared_experts.down_proj", shared.down_proj),
    ])
    for linear_name, linear in linears:
        if linear.weight.dtype != torch.bfloat16:
            raise RuntimeError(f"{name}.{linear_name} requires the audited BF16 original")
        weight_copy, scale_copy = linear.mono942
        plan.append(("dense_bf16_weight", f"{linear_name}.weight", linear.weight, weight_copy))
        plan.append(("dense_e8m0_scale", f"{linear_name}.weight_scale", linear.weight_scale, scale_copy))

    return plan, experts, method, linears


def _prepare_release(model, layers, rank):
    handles = {}
    identities = set()
    kept_copies = set()
    registered_originals = set()
    releases = []
    for name, layer in layers:
        plan, experts, method, linears = _plan_layer(layer, name)
        releases.append((layer, experts, method, linears))
        for category, tensor_name, tensor, mono_copy in plan:
            storage = tensor.untyped_storage()
            copy_storage = mono_copy.untyped_storage()
            identity = storage._cdata
            kept_copies.add(copy_storage._cdata)
            if (
                not tensor.is_cuda or tensor.device != mono_copy.device
                or storage.nbytes() == 0 or copy_storage.nbytes() == 0
                or identity == copy_storage._cdata or identity in identities
            ):
                raise RuntimeError(f"{name}.{tensor_name} has missing or aliased storage")
            identities.add(identity)
            if category.startswith("dense_"):
                registered_originals.add(id(tensor))
            handles[storage._weak_ref()] = dict(
                rank=rank, layer=layer.attn.layer_id, category=category,
                tensor=tensor_name, data_type=str(tensor.dtype).removeprefix("torch."),
                numel=tensor.numel(), released_bytes=storage.nbytes(),
                released_gib=storage.nbytes() / GIB,
            )

    if kept_copies & identities:
        raise RuntimeError("Mono copy aliases a release candidate in another projection")
    for name, tensor in (*model.named_parameters(remove_duplicate=False),
                         *model.named_buffers(remove_duplicate=False)):
        if id(tensor) not in registered_originals and tensor.untyped_storage()._cdata in identities:
            raise RuntimeError(f"Retained tensor {name} aliases a release candidate")

    return releases, handles


def _drop_originals(releases):
    for layer, experts, method, linears in releases:
        # The three conventional-path owners all refer to the routed scales.
        method.moe_kernel = None
        method.moe_quant_config = None
        method.w13_precision_config = None
        method.w2_precision_config = None
        experts.w13_weight = None
        experts.w2_weight = None
        for _, linear in linears:
            linear.weight = None
            linear.weight_scale = None
        # These are optional preshuffle scale caches for conventional attention.
        # ROCm fallback lazily keeps a BF16 view of the original wo_a.
        if hasattr(layer.attn.wo_a, "_dsv4_wo_a_bf16"):
            del layer.attn.wo_a._dsv4_wo_a_bf16
        layer.attn._wqa_wkv_scale = None
        layer.attn._wo_b_scale = None
        layer.mono.originals_released = True


def release_model_originals(model, *, label="startup"):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.models.deepseek_v41.amd.model import DeepseekV4DecoderLayer
    from vllm.models.deepseek_v41.amd.mono_decode import _max_rows, _on_gfx942

    if get_tensor_model_parallel_world_size() != 4 or not _on_gfx942() or _max_rows() != 96:
        raise RuntimeError("Original weight release requires gfx942 TP4 and SDL304")
    rank = get_tensor_model_parallel_rank()
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, DeepseekV4DecoderLayer)]
    if sorted(layer.attn.layer_id for _, layer in layers) != list(range(40)):
        raise RuntimeError("Original weight release requires all 40 target layers")
    started = time.perf_counter()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    allocated_before = torch.cuda.memory_allocated()
    free_before, _ = torch.cuda.mem_get_info()

    releases, handles = _prepare_release(model, layers, rank)
    try:
        _drop_originals(releases)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        allocated_after = torch.cuda.memory_allocated()
        free_after, _ = torch.cuda.mem_get_info()
        for handle, row in handles.items():
            row["storage_expired"] = torch.UntypedStorage._expired(handle)
            row["storage_bytes_after"] = 0 if row["storage_expired"] else row["released_bytes"]
    finally:
        for handle in handles:
            torch.UntypedStorage._free_weak_ref(handle)

    rows = list(handles.values())
    total = sum(row["released_bytes"] for row in rows)
    summary = dict(
        rank=rank, released_storage_bytes=total, bytes_allocated_before=allocated_before,
        bytes_allocated_after=allocated_after, allocated_drop_bytes=allocated_before - allocated_after,
        device_free_before_bytes=free_before, device_free_after_bytes=free_after,
        device_free_gain_bytes=free_after - free_before,
        storages_expired=sum(row["storage_expired"] for row in rows), storage_count=len(rows),
        release_seconds=time.perf_counter() - started,
    )
    run_dir = os.environ.get("RUN_DIR")
    if run_dir:
        out = Path(run_dir)
        with (out / f"{label}-release-rank{rank}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (out / f"{label}-release-rank{rank}.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")

    expired = [row for row in rows if not row["storage_expired"]]
    if expired or summary["allocated_drop_bytes"] < total:
        raise RuntimeError(f"Mono originals remain allocated: {summary}, {expired[:12]}")
    logger.info("Mono release %s rank %d: %.6f GiB across %d expired storages (%.6f GiB allocator drop)",
                label, rank, total / GIB, len(rows), summary["allocated_drop_bytes"] / GIB)
    return summary
