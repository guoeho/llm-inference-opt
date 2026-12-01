#!/usr/bin/env python3
"""Three-arm MI325X single-layer MoE benchmark & FP32 gate (W4A16, Packed INT4, Exact MXFP4->FP8)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE.parent / "src"

D, GLOBAL_I, CHECKPOINT_EXPERTS, TOPK = 5120, 2304, 384, 6
LIMIT, ROUTED_SCALE = 10.0, 1.5
ARMS = ("a16w4", "int4_a8w4", "mxfp4_fp8")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_reference(torch, packed, scales):
    """Independent E2M1 arithmetic; no adapter or candidate decode helper."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    exponent, mantissa = ((codes >> 1) & 3).int(), (codes & 1).float()
    magnitude = torch.where(
        exponent == 0,
        mantissa * 0.5,
        (1 + mantissa * 0.5) * torch.exp2(exponent.float() - 1),
    )
    return (
        magnitude
        * torch.where((codes & 8) != 0, -1.0, 1.0)
        * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)
    )


def errors(torch, actual, reference):
    actual, reference = actual.float(), reference.float()
    if not bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        return {"finite": False, "relative_l2": None, "max_abs": None}
    difference, norm = actual - reference, float(reference.norm())
    return {
        "finite": True,
        "relative_l2": float(difference.norm()) / max(norm, 1e-12),
        "max_abs": float(difference.abs().max()),
        "reference_l2": norm,
    }


def load_weights(torch, model: Path, experts: int, tp: int, logical_i: int, padded_i: int):
    """Load a contiguous prefix of layer-0 experts, rank0 TP shard only."""
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shapes = ((experts, 2 * padded_i, D // 2), (experts, D, padded_i // 2))
    raw = [torch.zeros(shape, dtype=torch.uint8, device="cuda") for shape in shapes]
    scales = [
        torch.full((*shape[:-1], shape[-1] // 16), 127, dtype=torch.uint8, device="cuda")
        for shape in shapes
    ]
    shards = sorted(
        {
            index[f"layers.0.ffn.experts.{e}.{w}.{kind}"]
            for e in range(experts)
            for w in ("w1", "w2", "w3")
            for kind in ("weight", "scale")
        }
    )
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(safe_open(model / name, framework="pt", device="cpu"))
            for name in shards
        }

        def tensor(expert: int, projection: str, kind: str):
            key = f"layers.0.ffn.experts.{expert}.{projection}.{kind}"
            return files[index[key]].get_tensor(key).view(torch.uint8)

        for expert in range(experts):
            for projection, offset in (("w1", 0), ("w3", padded_i)):
                weight, scale = tensor(expert, projection, "weight"), tensor(expert, projection, "scale")
                if weight.shape != (GLOBAL_I, D // 2) or scale.shape != (GLOBAL_I, D // 32):
                    raise AssertionError((projection, weight.shape, scale.shape))
                raw[0][expert, offset : offset + logical_i].copy_(weight[:logical_i])
                scales[0][expert, offset : offset + logical_i].copy_(scale[:logical_i])
            weight, scale = tensor(expert, "w2", "weight"), tensor(expert, "w2", "scale")
            raw[1][expert, :, : logical_i // 2].copy_(weight[:, : logical_i // 2])
            scales[1][expert, :, : logical_i // 32].copy_(scale[:, : logical_i // 32])
    torch.cuda.synchronize()
    return tuple(zip(raw, scales)), {
        "model": str(model),
        "layer": 0,
        "expert_ids": list(range(experts)),
        "tp_size": tp,
        "tp_rank": 0,
        "config_sha256": sha256(model / "config.json"),
        "index_sha256": sha256(model / "model.safetensors.index.json"),
    }


def prepare_weights(torch, adapter, candidate, raw_pairs):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4

    native, packed, checks = [], [], {}
    for name, (raw, scales) in zip(("w13", "w2"), raw_pairs):
        if name == "w13":
            interleaved = torch.stack(raw.chunk(2, dim=1), dim=2).reshape(raw.shape)
            interleaved_s = torch.stack(scales.chunk(2, dim=1), dim=2).reshape(scales.shape)
        else:
            interleaved, interleaved_s = raw, scales
        native_w, _, native_s = _swizzle_mxfp4(interleaved, interleaved_s)
        native.append((native_w.storage.data, native_s.storage.data))
        del interleaved, interleaved_s, native_w, native_s
        if adapter is not None:
            qpacked, channel_scales = adapter.requant_experts_int4(raw, scales)
            packed.append((qpacked, channel_scales))
        sqerr = sqoriginal = maxerr = 0.0
        mismatch = nonfinite = elements = 0
        for expert in range(raw.shape[0]):
            original = decode_reference(torch, raw[expert], scales[expert])
            if adapter is not None:
                if not torch.equal(original, adapter.dequant_mxfp4(raw[expert], scales[expert])):
                    raise AssertionError(f"{name}/{expert}: independent FP4 decode differs")
                q, scale = adapter.int4_per_channel(original)
                if not torch.equal(scale, channel_scales[expert]):
                    raise AssertionError(f"{name}/{expert}: INT4 channel scale differs")
                difference = q.float() * scale - original
                sqerr += float(difference.square().sum(dtype=torch.float64))
                sqoriginal += float(original.square().sum(dtype=torch.float64))
                maxerr = max(maxerr, float(difference.abs().max()))
                del q, scale, difference
            row_scale = torch.exp2(scales[expert].amax(-1, keepdim=True).float() - 127 - 5)
            fp8_values = (original / row_scale).to(torch.float8_e4m3fnuz).float()
            reconstructed = fp8_values * row_scale
            mismatch += int(torch.count_nonzero(reconstructed != original))
            nonfinite += int(torch.count_nonzero(~torch.isfinite(reconstructed)))
            elements += original.numel()
            del original, row_scale, fp8_values, reconstructed
        checks[name] = {
            "int4_requantization": None
            if adapter is None
            else {
                "relative_l2": math.sqrt(sqerr / max(sqoriginal, 1e-30)),
                "max_abs": maxerr,
            },
            "independent_row_fp8_roundtrip": {
                "elements": elements,
                "mismatches": mismatch,
                "nonfinite": nonfinite,
                "exact": mismatch == 0 and nonfinite == 0,
            },
        }
    prepared = candidate.prepare_weights(
        raw_pairs[0][0], raw_pairs[0][1], raw_pairs[1][0], raw_pairs[1][1], mode="row"
    )
    torch.cuda.synchronize()
    return native, packed, prepared, checks


def make_functions(torch, triton, candidate, x, logits, native, packed, prepared, args):
    if "int4_a8w4" in args.arms:
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as native_module
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        sort_tokens,
        sort_tokens_fused,
    )
    from aiter.ops.triton.moe.moe_routing.topk import topk

    m, experts = x.shape[0], logits.shape[1]
    block_m = max(16, min(triton.next_power_of_2(max(1, m * TOPK // experts)), 128))
    hist_block_m = triton.next_power_of_2(max(1, m)) if m <= 16 else 32
    sort_fn = sort_tokens_fused if m <= 16 else sort_tokens
    native_projection = native_module.moe_gemm_a16w4
    if args.strong_a16 and not getattr(native_module, "_native_a16_tune_installed", False):
        os.environ.setdefault("NATIVE_A16_BLOCK_N", "128")
        os.environ.setdefault("NATIVE_A16_BLOCK_K", "128")
        os.environ.setdefault("NATIVE_A16_NUM_WARPS", "4")
        os.environ.setdefault("NATIVE_A16_NUM_STAGES", "1")
        os.environ.setdefault("NATIVE_A16_KPACK", "2")
        sys.path.insert(0, str(SRC_ROOT / "mi325x_strong_a16"))
        import native_tune_adapter

        native_tune_adapter.install(native_module)
    candidate_projection = None
    if args.candidate_api == "aiter":
        import aiter_fp8_adapter

        if native_projection is aiter_fp8_adapter.moe_gemm_a16w4:
            raise RuntimeError("Baseline AITER entry point was already replaced.")
        aiter_fp8_adapter.register_native(native_projection)
        candidate_projection = aiter_fp8_adapter.moe_gemm_a16w4

    def routes():
        return topk(
            logits,
            TOPK,
            apply_softmax=False,
            score_mode="sqrtsoftplus",
            renorm=True,
            routed_scaling_factor=ROUTED_SCALE,
            HIST_BLOCK_M=32,
        )

    def run_aiter(projection):
        weights, ids, bits = routes()
        hist, gather, scatter, gammas, off_raw, off_pad, pid_map = sort_fn(
            weights, ids, experts, bits, block_m, hist_block_m
        )
        rd = RoutingData(
            block_m, gammas, hist, experts, TOPK, ExptData(hist, off_raw, off_pad, pid_map), topk_ids=ids
        )
        h = projection(
            x,
            native[0][0],
            None,
            native[0][1],
            routing_data=rd,
            gather_indx=gather,
            gammas=None,
            swizzle_mx_scale=None,
            apply_swiglu=True,
            alpha=1.0,
            limit=LIMIT,
            swiglu_add_residual=False,
            backend="triton",
        )
        return projection(
            h,
            native[1][0],
            None,
            native[1][1],
            routing_data=rd,
            scatter_indx=scatter,
            gammas=rd.gate_scal,
            swizzle_mx_scale=None,
            backend="triton",
        )

    def a16w4():
        return run_aiter(native_projection)

    def int4_a8w4():
        weights, ids, _ = routes()
        return fused_moe(
            x,
            packed[0][0],
            packed[1][0],
            weights,
            ids.to(torch.int32),
            activation=ActivationType.Silu,
            quant_type=QuantType.per_Token,
            w1_scale=packed[0][1],
            w2_scale=packed[1][1],
            dtype=torch.bfloat16,
            hidden_pad=0,
            intermediate_pad=0,
            swiglu_limit=LIMIT,
        )

    def mxfp4_fp8():
        if args.candidate_api == "aiter":
            return run_aiter(candidate_projection)
        weights, ids, bits = routes()
        routing = sort_fn(weights, ids, experts, bits, args.block_m, hist_block_m)
        return candidate.fused_moe(
            x,
            prepared,
            weights,
            ids.to(torch.int32),
            activation_group=args.activation_group,
            block_m=args.block_m,
            block_n=args.block_n,
            block_k=args.block_k,
            routing_tuple=routing,
        )

    choices = dict(a16w4=a16w4, int4_a8w4=int4_a8w4, mxfp4_fp8=mxfp4_fp8)
    return {arm: choices[arm] for arm in args.arms}, routes, block_m


def references(torch, adapter, x, ids, route_weights, raw_pairs, padded_i):
    import torch.nn.functional as functional

    outputs = [
        torch.zeros((x.shape[0], D), dtype=torch.float32, device="cuda")
        for _ in range(2 if adapter is not None else 1)
    ]
    for expert in ids.unique().tolist():
        selected = (ids == expert).nonzero(as_tuple=False)
        tokens, slots = selected[:, 0], selected[:, 1]
        matrices = []
        for raw, scales in raw_pairs:
            original = decode_reference(torch, raw[expert], scales[expert])
            if adapter is not None:
                q, scale = adapter.int4_per_channel(original)
                matrices.append((original, q.float() * scale))
            else:
                matrices.append((original,))
        for kind in range(len(outputs)):
            w13, w2 = matrices[0][kind], matrices[1][kind]
            gate_up = x[tokens].float() @ w13.T
            gate, up = gate_up[:, :padded_i], gate_up[:, padded_i:]
            h = functional.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)
            outputs[kind].index_add_(0, tokens, (h @ w2.T) * route_weights[tokens, slots, None])
    return outputs


def check_shape(torch, adapter, functions, routes, x, raw_pairs, padded_i, seed, args):
    outputs = {arm: function() for arm, function in functions.items()}
    torch.cuda.synchronize()
    finite = {arm: bool(torch.isfinite(value).all()) for arm, value in outputs.items()}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = torch.randperm(x.shape[0], generator=generator)[: args.reference_tokens].cuda()
    weights, ids, _ = routes()
    refs = references(torch, adapter, x[rows], ids[rows].int(), weights[rows], raw_pairs, padded_i)
    mx_ref = refs[0]
    metrics = {
        "a16w4_vs_mxfp4_fp32_reference": errors(torch, outputs["a16w4"][rows], mx_ref),
        "mxfp4_fp8_vs_mxfp4_fp32_reference": errors(torch, outputs["mxfp4_fp8"][rows], mx_ref),
        "mxfp4_fp8_vs_a16w4_full_output": errors(torch, outputs["mxfp4_fp8"], outputs["a16w4"]),
    }
    gates = {
        "a16w4_vs_mxfp4_fp32_reference": 0.03,
        "mxfp4_fp8_vs_mxfp4_fp32_reference": args.candidate_tolerance,
    }
    if "int4_a8w4" in outputs:
        int4_ref = refs[1]
        metrics.update(
            {
                "int4_a8w4_vs_int4_fp32_reference": errors(torch, outputs["int4_a8w4"][rows], int4_ref),
                "int4_fp32_reference_vs_mxfp4_fp32_reference": errors(torch, int4_ref, mx_ref),
                "int4_a8w4_vs_a16w4_full_output": errors(torch, outputs["int4_a8w4"], outputs["a16w4"]),
            }
        )
        gates["int4_a8w4_vs_int4_fp32_reference"] = 0.06
    passed = all(finite.values()) and all(
        metrics[k]["relative_l2"] is not None and metrics[k]["relative_l2"] < limit
        for k, limit in gates.items()
    )
    return {
        "passed": passed,
        "full_output_finite": finite,
        "acceptance_relative_l2_lt": gates,
        "metrics": metrics,
    }


def event_time_us(torch, function, iterations: int):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    output = None
    for _ in range(iterations):
        output = function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations, output


def time_shape(torch, functions, args):
    graphs, graph_outputs, graph_checks = {}, {}, {}
    arms = tuple(functions)
    for arm in arms:
        for _ in range(3):
            functions[arm]()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_outputs[arm] = functions[arm]()
        graphs[arm] = graph
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        eager = functions[arm]()
        graph_checks[arm] = errors(torch, graph_outputs[arm], eager)
        if graph_checks[arm]["relative_l2"] is None or graph_checks[arm]["relative_l2"] >= 0.02:
            raise AssertionError(f"{arm}: graph/eager after 20 replays failed: {graph_checks[arm]}")
    iterations = {}
    for arm in arms:
        est, _ = event_time_us(torch, graphs[arm].replay, 3)
        iterations[arm] = max(10, min(100, math.ceil(100000 / max(est, 0.01))))
    rounds = []
    for round_id in range(args.rounds):
        order = arms[round_id % len(arms) :] + arms[: round_id % len(arms)]
        if round_id % 2:
            order = order[::-1]
        sample = {"round": round_id + 1, "order": list(order), "latency_us": {}}
        for arm in order:
            sample["latency_us"][arm], _ = event_time_us(torch, graphs[arm].replay, iterations[arm])
        rounds.append(sample)
    means = {arm: statistics.mean(r["latency_us"][arm] for r in rounds) for arm in arms}
    eager = {arm: event_time_us(torch, functions[arm], args.eager_iterations)[0] for arm in arms}
    return {
        "primary_mode": "CUDA/HIP graph replay; GPU events per full local MoE call",
        "mean_us": means,
        "eager_gpu_event_us": eager,
        "latency_reduction_percent_vs_a16": {
            arm: 100 * (1 - means[arm] / means["a16w4"]) for arm in arms if arm != "a16w4"
        },
        "rounds": rounds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to DeepSeek-V4.1-Flash checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory for JSON results")
    parser.add_argument("--experts", type=int, choices=(8, 16, 384), default=384)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["a16w4", "mxfp4_fp8"])
    parser.add_argument("--tokens", type=int, nargs="+", default=[16, 64, 1024])
    parser.add_argument("--candidate-dir", type=Path, default=SRC_ROOT / "mi325x_exact_fp8")
    parser.add_argument("--candidate-api", choices=("standalone", "aiter"), default="aiter")
    parser.add_argument("--int4-adapter-dir", type=Path, default=SRC_ROOT / "mi325x_packed_int4")
    parser.add_argument("--activation-group", type=int, choices=(0, 128), default=0)
    parser.add_argument("--block-m", type=int, default=16)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=256)
    parser.add_argument("--candidate-tolerance", type=float, default=0.06)
    parser.add_argument("--reference-tokens", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--eager-iterations", type=int, default=20)
    parser.add_argument("--no-strong-a16", dest="strong_a16", action="store_false", help="Use untuned stock A16W4 instead of BM>=64 tuned strong A16W4")
    parser.set_defaults(strong_a16=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be absent or empty.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        AITER_MOE_CK_SILU_CLAMP="1",
        AITER_BYPASS_TUNE_CONFIG="1",
        GPU_ARCHS="gfx942",
        MXFP4_FP8_PROJECTIONS="both",
        MXFP4_FP8_ACT_GROUP=str(args.activation_group),
        MXFP4_FP8_AUTO_TILES="1",
    )

    result = {"passed": False, "cases": [], "started_unix_s": time.time()}
    started = time.monotonic()
    try:
        import torch
        import triton

        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        if properties.gcnArchName.split(":")[0] != "gfx942":
            raise RuntimeError(f"Expected gfx942, got {properties.gcnArchName}")
        torch.set_float32_matmul_precision("highest")

        adapter = None
        if "int4_a8w4" in args.arms:
            sys.path.insert(0, str(args.int4_adapter_dir))
            adapter = importlib.import_module("dsv41_packed_int4")
        sys.path.insert(0, str(args.candidate_dir))
        candidate = importlib.import_module("mxfp4_fp8")

        logical_i = GLOBAL_I // args.tp
        padded_i = ((logical_i + 255) // 256) * 256
        with torch.inference_mode():
            raw_pairs, result["checkpoint"] = load_weights(
                torch, args.model, args.experts, args.tp, logical_i, padded_i
            )
            native, packed, prepared, result["weight_checks"] = prepare_weights(
                torch, adapter, candidate, raw_pairs
            )
            if not all(s["independent_row_fp8_roundtrip"]["exact"] for s in result["weight_checks"].values()):
                raise AssertionError("Independent FP8 row-scaled weight roundtrip is not exact.")
            for m in args.tokens:
                seed = 796000 + m
                generator = torch.Generator(device="cpu").manual_seed(seed)
                x = torch.randn((m, D), generator=generator).to(torch.bfloat16).cuda()
                logits = torch.randn((m, args.experts), generator=generator, dtype=torch.float32).cuda()
                functions, routes, block_m = make_functions(
                    torch, triton, candidate, x, logits, native, packed, prepared, args
                )
                case = {"tokens": m, "seed": seed, "native_routing_block_m": block_m, "passed": False}
                case["correctness"] = check_shape(
                    torch, adapter, functions, routes, x, raw_pairs, padded_i, seed, args
                )
                if not case["correctness"]["passed"]:
                    raise AssertionError(f"E{args.experts}/M{m}: numerical acceptance failed")
                if not args.check_only:
                    case["timing"] = time_shape(torch, functions, args)
                case["passed"] = True
                write_json(args.output_dir / f"m{m}.json", case)
                result["cases"].append(case)
                print(json.dumps(case, allow_nan=False), flush=True)
            result["passed"] = True
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        result["elapsed_s"] = time.monotonic() - started
        write_json(args.output_dir / "summary.json", result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
