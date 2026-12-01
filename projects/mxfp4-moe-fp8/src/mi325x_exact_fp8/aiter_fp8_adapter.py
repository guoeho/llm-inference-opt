"""AITER MoE adapter for exact MXFP4 -> register E4M3FNUZ decoding on gfx942.

Uses NS1 full-tile loads, hoisted SWAR LUT constants, and precomputed K32 FP8
base bytes with 32-bit word broadcast (`v_perm_b32` paired-nibble decode).
BLOCK_N counts raw weight rows (including adjacent gate/up). Defaults: BM16
uses BN128, larger BM uses BN256; BK256 for per-token activation and BK128 for
group-128 activation.
"""
import os

import torch
import triton
import triton.language as tl

from mxfp4_fp8 import quantize_activations


_REFERENCE_CACHE = {}
_ORIGINAL = None
_TILE_LOGGED = set()


@triton.jit
def _widen_fp4(code, delta):
    """Pack four K-adjacent bytes into an actual i32 asm operand.

    Avoid LLVM vector<i8> inline-asm operands from Triton's pack=4 lowering.
    Normal FNUZ row references require delta in [-6, 5]. Earlyclobber keeps
    all scratch/output registers distinct from both live packed inputs.
    """
    tl.static_assert(len(code.shape) == 1 or len(code.shape) == 2)
    tl.static_assert(code.shape[0] % 4 == 0)
    base = (0x38 + (delta << 3)).to(tl.uint8).to(tl.uint32)
    code = code.to(tl.uint32)
    if len(code.shape) == 1:
        # [..., pair-of-pairs] keeps the sole contiguous axis in each word.
        c_even, c_odd = tl.split(code.reshape(code.shape[0] // 4, 2, 2))
        b_even, b_odd = tl.split(base.reshape(code.shape[0] // 4, 2, 2))
    else:
        # [Kpacked,N] is physically K-contiguous. Never group adjacent N.
        c4 = code.reshape(code.shape[0] // 4, 4, code.shape[1]).permute(0, 2, 1)
        b4 = base.reshape(code.shape[0] // 4, 4, code.shape[1]).permute(0, 2, 1)
        c_even, c_odd = tl.split(c4.reshape(code.shape[0] // 4, code.shape[1], 2, 2))
        b_even, b_odd = tl.split(b4.reshape(code.shape[0] // 4, code.shape[1], 2, 2))
    c0, c2 = tl.split(c_even)
    c1, c3 = tl.split(c_odd)
    b0, b2 = tl.split(b_even)
    b1, b3 = tl.split(b_odd)
    packed_code = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
    packed_base = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    out, _scratch_m, _scratch_nz, _scratch_correction = tl.inline_asm_elementwise(
        asm="""
        v_and_b32 $1, 0x07070707, $4
        v_mov_b32 $2, 0x1c181410
        v_mov_b32 $3, 0x0c080000
        v_perm_b32 $0, $2, $3, $1
        v_add_u32 $0, $0, $5
        v_mov_b32 $2, -1
        v_mov_b32 $3, 0xffffff00
        v_perm_b32 $1, $2, $3, $1
        v_and_b32 $2, 0x08080808, $4
        v_lshlrev_b32 $2, 4, $2
        v_or_b32 $0, $0, $2
        v_and_b32 $0, $0, $1
        """,
        constraints="=&v,=&v,=&v,=&v,v,v",
        args=(packed_code, packed_base),
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    q0 = (out & 255).to(tl.uint8)
    q1 = ((out >> 8) & 255).to(tl.uint8)
    q2 = ((out >> 16) & 255).to(tl.uint8)
    q3 = (out >> 24).to(tl.uint8)
    # Reverse the two splits, then restore [Kpacked,N] or the 1D probe shape.
    q4 = tl.join(tl.join(q0, q2), tl.join(q1, q3))
    if len(code.shape) == 1:
        unpacked = q4.reshape(code.shape[0])
    else:
        unpacked = q4.reshape(code.shape[0] // 4, code.shape[1], 4).permute(0, 2, 1).reshape(code.shape[0], code.shape[1])
    return unpacked.to(tl.float8e4b8, bitcast=True)


@triton.jit
def _widen_fp4_pair(code, packed_base):
    """Decode both nibbles with one byte-word packing and shared SWAR LUTs.

    packed_base contains one repeated-byte uint32 per group of four packed
    input bytes. Each K32 scale contributes four such words. Preserves exact
    MXFP4 weight values in E4M3FNUZ normal representation.
    """
    tl.static_assert(len(code.shape) == 1 or len(code.shape) == 2)
    tl.static_assert(code.shape[0] % 4 == 0)
    tl.static_assert(packed_base.shape[0] * 4 == code.shape[0])
    code = code.to(tl.uint32)
    if len(code.shape) == 1:
        c_even, c_odd = tl.split(code.reshape(code.shape[0] // 4, 2, 2))
    else:
        c4 = code.reshape(code.shape[0] // 4, 4, code.shape[1]).permute(0, 2, 1)
        c_even, c_odd = tl.split(c4.reshape(code.shape[0] // 4, code.shape[1], 2, 2))
    c0, c2 = tl.split(c_even)
    c1, c3 = tl.split(c_odd)
    packed_code = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
    low_word, high_word, _m0, _m1, _scratch0, _scratch1 = tl.inline_asm_elementwise(
        asm="""
        v_and_b32 $2, 0x07070707, $6
        v_lshrrev_b32 $3, 4, $6
        v_and_b32 $3, 0x07070707, $3
        v_perm_b32 $0, $8, $9, $2
        v_perm_b32 $1, $8, $9, $3
        v_add_u32 $0, $0, $7
        v_add_u32 $1, $1, $7
        v_perm_b32 $2, $10, $11, $2
        v_perm_b32 $3, $10, $11, $3
        v_and_b32 $4, 0x08080808, $6
        v_lshlrev_b32 $4, 4, $4
        v_or_b32 $0, $0, $4
        v_and_b32 $4, 0x80808080, $6
        v_or_b32 $1, $1, $4
        v_and_b32 $0, $0, $2
        v_and_b32 $1, $1, $3
        """,
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=(packed_code, packed_base,
              tl.full((), 0x1c181410, tl.uint32),
              tl.full((), 0x0c080000, tl.uint32),
              tl.full((), 0xffffffff, tl.uint32),
              tl.full((), 0xffffff00, tl.uint32)),
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    l0, h0 = (low_word & 255).to(tl.uint8), (high_word & 255).to(tl.uint8)
    l1, h1 = ((low_word >> 8) & 255).to(tl.uint8), ((high_word >> 8) & 255).to(tl.uint8)
    l2, h2 = ((low_word >> 16) & 255).to(tl.uint8), ((high_word >> 16) & 255).to(tl.uint8)
    l3, h3 = (low_word >> 24).to(tl.uint8), (high_word >> 24).to(tl.uint8)
    lo = tl.join(tl.join(l0, l2), tl.join(l1, l3))
    hi = tl.join(tl.join(h0, h2), tl.join(h1, h3))
    if len(code.shape) == 1:
        lo = lo.reshape(code.shape[0])
        hi = hi.reshape(code.shape[0])
    else:
        lo = lo.reshape(code.shape[0] // 4, code.shape[1], 4).permute(0, 2, 1).reshape(code.shape[0], code.shape[1])
        hi = hi.reshape(code.shape[0] // 4, code.shape[1], 4).permute(0, 2, 1).reshape(code.shape[0], code.shape[1])
    return lo.to(tl.float8e4b8, bitcast=True), hi.to(tl.float8e4b8, bitcast=True)


@triton.jit
def _projection(X, XS, W, WS, R, Gather, Hist, Offs, OffsPad, Map, ExpertMap, Gammas, Y,
                WSE: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
                SSE: tl.constexpr, SSN: tl.constexpr, SSK: tl.constexpr,
                RAW_N: tl.constexpr, K: tl.constexpr, XWIDTH: tl.constexpr,
                NOUT: tl.constexpr, TOPK: tl.constexpr, XGROUPS: tl.constexpr,
                GATHER: tl.constexpr, HAS_MAP: tl.constexpr, HAS_GAMMAS: tl.constexpr,
                SWIGLU: tl.constexpr, ALPHA: tl.constexpr,
                HAS_LIMIT: tl.constexpr, LIMIT: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
                AGROUP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, GRID_N: tl.constexpr,
                EXPERTS: tl.constexpr, W_CACHE: tl.constexpr,
                GROUP_M: tl.constexpr = 4, XCD_SWIZZLE: tl.constexpr = 8):
    tl.static_assert(BK % 32 == 0)
    tl.static_assert(not SWIGLU or BN % 2 == 0)
    pid = tl.program_id(0)
    actual_m = tl.load(OffsPad + EXPERTS)
    tl.assume(actual_m >= 0)
    actual_tiles = actual_m * GRID_N
    if pid >= actual_tiles:
        return
    if XCD_SWIZZLE > 1:
        per_xcd = actual_tiles // XCD_SWIZZLE
        extra_xcd = actual_tiles % XCD_SWIZZLE
        xcd = pid % XCD_SWIZZLE
        pid = xcd * per_xcd + tl.minimum(xcd, extra_xcd) + pid // XCD_SWIZZLE
    group_width = GROUP_M * GRID_N
    first_m = (pid // group_width) * GROUP_M
    group_m = tl.minimum(actual_m - first_m, GROUP_M)
    in_group = pid % group_width
    pid_m = first_m + in_group % group_m
    pid_n = in_group // group_m
    desc = tl.load(Map + pid_m)
    if desc == -1:
        return
    expert = desc & 65535
    block = desc >> 16
    weight_expert = expert
    if HAS_MAP:
        weight_expert = tl.load(ExpertMap + expert)
        if weight_expert < 0:
            return
    count = tl.load(Hist + expert)
    if count <= 0:
        return
    start = tl.load(Offs + expert)
    mm = block * BM + tl.arange(0, BM)
    wrapped_m = tl.max_contiguous(tl.multiple_of(mm % count, BM), BM)
    if GATHER:
        source = tl.load(Gather + start + wrapped_m).to(tl.int32) // TOPK
    else:
        source = start + wrapped_m
    nn = pid_n * BN + tl.arange(0, BN)
    nn = tl.max_contiguous(tl.multiple_of(nn, BN), BN)
    pk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK // 2), BK // 2), BK // 2)
    kk = tl.arange(0, BK)
    sk = tl.arange(0, BK // 32)
    # Keep the >2GiB expert offset wide, while tile offsets stay vectorizable.
    w_base = W + weight_expert.to(tl.int64) * WSE
    s_base = WS + weight_expert.to(tl.int64) * SSE
    ref = tl.load(R + weight_expert.to(tl.int64) * RAW_N + nn, nn < RAW_N, 0)
    weight_scale = ((ref + 127) << 23).to(tl.float32, bitcast=True)
    x_ptrs = X + source.to(tl.int64)[:, None] * XWIDTH + kk[None, :]
    # Kpacked is the first, physically contiguous dimension, matching native.
    w_ptrs = w_base + pk[:, None] * WSK + nn[None, :] * WSN
    s_ptrs = s_base + nn[:, None] * SSN + sk[None, :] * SSK
    acc = tl.zeros((BM, BN), tl.float32)
    for kb in range(tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, kb * BK + kk[None, :] < K, 0.0)
        # The pid mapping bounds pid_n below GRID_N. With complete N/K
        # tiles, every weight lane is in bounds; keep the masked fallback.
        if RAW_N % BN == 0 and GRID_N * BN <= RAW_N and K % BK == 0:
            packed = tl.load(w_ptrs, cache_modifier=W_CACHE).to(tl.int32)
        else:
            packed = tl.load(w_ptrs,
                             (nn[None, :] < RAW_N) & (kb * BK + 2 * pk[:, None] < K),
                             0, cache_modifier=W_CACHE).to(tl.int32)
        base = tl.trans(tl.load(s_ptrs,
                           (nn[:, None] < RAW_N) & ((kb * BK + sk[None, :] * 32) < K),
                           0x38)).to(tl.uint32)
        # Precomputed byte -> one replicated-byte word, before broadcasting.
        # One K32 block has16 packed bytes =4 SWAR words of4 bytes each.
        base_word = base * 0x01010101
        packed_base = tl.broadcast_to(base_word[:, None, :], (BK // 32, 4, BN)).reshape(BK // 8, BN)
        low, high = _widen_fp4_pair(packed, packed_base)
        # [K/2,N,lo/hi] -> [K/2,lo/hi,N] -> [K,N], without duplicate loads.
        b = tl.join(low, high).permute(0, 2, 1).reshape(BK, BN)
        if AGROUP == 0:
            acc = tl.dot(a, b, acc)
        else:
            act_scale = tl.load(XS + source.to(tl.int64) * XGROUPS + (kb * BK) // AGROUP)
            acc += tl.dot(a, b) * act_scale[:, None]
        x_ptrs += BK
        w_ptrs += (BK // 2) * WSK
        s_ptrs += (BK // 32) * SSK
    if AGROUP == 0:
        act_scale = tl.load(XS + source)
        acc *= act_scale[:, None]
    out = acc * weight_scale[None, :]
    if SWIGLU:
        gate, up = tl.split(out.reshape(BM, BN // 2, 2))
        if HAS_LIMIT:
            gate = tl.minimum(gate, LIMIT)
            up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        gate = gate / (1.0 + tl.exp(-ALPHA * gate))
        if ADD_RESIDUAL:
            out = tl.fma(gate, up, gate)
        else:
            out = gate * up
        out_n = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    else:
        out_n = nn
    if HAS_GAMMAS:
        gamma = tl.load(Gammas + start + mm, mm < count, 0)
        out *= gamma[:, None]
    tl.store(Y + (start + mm).to(tl.int64)[:, None] * NOUT + out_n[None, :], out,
             (mm[:, None] < count) & (out_n[None, :] < NOUT))


def _reference_key(w, scale):
    return (w.data_ptr(), scale.data_ptr(), tuple(w.shape), tuple(w.stride()),
            tuple(scale.shape), tuple(scale.stride()))


def _release_enabled():
    return os.environ.get("MXFP4_FP8_RELEASE_SCALE") == "1"


def _references(w, scale, *, prepare_original=False):
    if w.ndim != 3 or scale.ndim != 3 or w.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise TypeError("AITER MXFP4 storage and E8M0 scales must be rank-3 uint8")
    key = _reference_key(w, scale)
    cached = _REFERENCE_CACHE.get(key)
    if cached is not None:
        return cached[2:]
    if _release_enabled() and not prepare_original:
        raise RuntimeError("FP8-MXFP4 K32 metadata missing for preloaded scale")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FP8-MXFP4 reference metadata was not prepared before Graph capture")
    # AITER's data tensors use [E,Kpacked,N]; transpose gives checkpoint's
    # [E,N,Kpacked] interpretation without copying the original FP4 payload.
    raw = w.transpose(1, 2)
    raw_scale = scale.transpose(1, 2)
    if tuple(raw_scale.shape) != (*raw.shape[:2], raw.shape[2] // 16):
        raise ValueError(f"unsupported AITER MXFP4 storage {w.shape}, {scale.shape}")
    hi = raw_scale.amax(-1).to(torch.int32)
    lo = raw_scale.amin(-1).to(torch.int32)
    if bool((hi == 255).any()) or int((hi - lo).amax()) > 11:
        raise ValueError("FP8-MXFP4 row requires finite E8M0 codes and exponent span <=11")
    refs = (hi - 132).contiguous()
    if int(refs.amin()) < -126 or int(refs.amax()) > 127:
        raise ValueError("FP32 channel reference is out of normal range")
    # Immutable load-time sidecar: keep the exact original scale layout.
    # Retain original w/scale ownership in the cache; only this uint8 sidecar
    # is read by timed kernels. R remains unchanged for the epilogue.
    base = torch.empty_strided(raw_scale.shape, raw_scale.stride(),
                               dtype=torch.uint8, device=raw_scale.device)
    base.copy_(0x38 + ((raw_scale.to(torch.int32) - 127 - refs[:, :, None]) << 3))
    _REFERENCE_CACHE[key] = (w, scale, raw, base, refs)
    return raw, base, refs


def release_loaded_scales(method, layer):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import weight_mx_scale

    if os.environ.get("MXFP4_FP8_PROJECTIONS", "both") not in ("all", "both"):
        raise ValueError("FP8-MXFP4 scale release requires both exact FP8 projections")
    released = {}
    for name in ("w13", "w2"):
        w = getattr(layer, f"{name}_weight_triton").storage.data
        parameter = getattr(layer, f"{name}_weight_scale")
        storage = weight_mx_scale(getattr(method, f"{name}_precision_config")).storage
        original = storage.data
        if parameter.data_ptr() != original.data_ptr():
            raise RuntimeError(f"Layer parameter and Triton storage differ for {name}")
        if not torch.cuda.get_device_properties(w.device).gcnArchName.startswith("gfx942"):
            raise RuntimeError("FP8-MXFP4 scale release requires gfx942")

        original_key = _reference_key(w, original)
        raw, base, refs = _references(w, original, prepare_original=True)
        replacement = base.transpose(1, 2)
        parameter.data = replacement
        storage.data = parameter.data
        _REFERENCE_CACHE[_reference_key(w, storage.data)] = (w, storage.data, raw, base, refs)
        del _REFERENCE_CACHE[original_key]
        released[name] = original.untyped_storage().nbytes()
    return released


def install_scale_release(module):
    method = module.Mxfp4MoEMethod
    original = method._setup_kernel

    def setup_kernel(self, layer, *args, **kwargs):
        result = original(self, layer, *args, **kwargs)
        if self.mxfp4_backend.name == "AITER_TRITON_MXFP4_BF16":
            released = release_loaded_scales(self, layer)
            print(f"[MXFP4_FP8_RELEASE_SCALE] device={layer.w13_weight_scale.device} "
                  f"layer={layer.layer_name} w13_bytes={released['w13']} "
                  f"w2_bytes={released['w2']} released_bytes={sum(released.values())}", flush=True)
        return result

    method._setup_kernel = setup_kernel


def moe_gemm_a16w4(
    x, w, x_scales, w_scales, x_static_scale=None, quant_static_scale=None,
    bias=None, routing_data=None, gather_indx=None, scatter_indx=None,
    gammas=None, swizzle_mx_scale=None, out_dtype=torch.bfloat16,
    apply_swiglu=False, alpha=1.0, limit=1.0, swiglu_add_residual=True,
    unpadded_N=None, unpadded_K=None, backend=None, expert_map=None,
    gate_valid=None,
):
    """AITER API adapter with explicit FP8 MFMA and original routing semantics."""
    selection = os.environ.get("MXFP4_FP8_PROJECTIONS", "both")
    if selection == "all":
        selection = "both"
    if selection not in ("both", "w13", "w2"):
        raise ValueError("MXFP4_FP8_PROJECTIONS must be both/w13/w2")
    selected = selection == "both" or selection == ("w13" if apply_swiglu else "w2")
    if not selected:
        if _ORIGINAL is None:
            raise RuntimeError("selective projection mode requires install()")
        return _ORIGINAL(
            x, w, x_scales, w_scales, x_static_scale, quant_static_scale, bias,
            routing_data, gather_indx=gather_indx, scatter_indx=scatter_indx,
            gammas=gammas, swizzle_mx_scale=swizzle_mx_scale, out_dtype=out_dtype,
            apply_swiglu=apply_swiglu, alpha=alpha, limit=limit,
            swiglu_add_residual=swiglu_add_residual, unpadded_N=unpadded_N,
            unpadded_K=unpadded_K, backend=backend, expert_map=expert_map,
            gate_valid=gate_valid)
    if any(value is not None for value in (x_scales, x_static_scale, quant_static_scale, bias)):
        raise NotImplementedError("FP8-MXFP4 adapter expects unquantized BF16 input and no bias")
    if swizzle_mx_scale is not None or backend not in (None, "triton"):
        raise NotImplementedError("only gfx942 unswizzled scales and Triton are supported")
    if routing_data is None or routing_data.expt_data is None:
        raise ValueError("AITER ragged routing metadata is required")
    if not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("contiguous BF16 activations required")
    if expert_map is not None and gate_valid is None:
        raise ValueError("expert_map requires gate_valid for local reduction")
    raw, scales, refs = _references(w, w_scales)
    bm = routing_data.block_m
    agroup = int(os.environ.get("MXFP4_FP8_ACT_GROUP", "0"))
    bn = int(os.environ.get("MXFP4_FP8_BLOCK_N", "128" if bm == 16 else "256"))
    bk = int(os.environ.get("MXFP4_FP8_BLOCK_K", "128" if agroup else "256"))
    num_warps = int(os.environ.get("MXFP4_FP8_NUM_WARPS", "8" if bm >= 64 else "4"))
    num_stages = int(os.environ.get("MXFP4_FP8_NUM_STAGES", "2"))
    if os.environ.get("MXFP4_FP8_AUTO_TILES") == "1":
        # Two measured shapes; this changes tiles, every selected call uses FP8.
        bn = 128 if bm < 64 else 256
        bk = 256 if bm < 64 and agroup == 0 else 128
        num_warps, num_stages = 4, 1
    if num_warps not in (4, 8) or num_stages not in (1, 2, 3, 4):
        raise ValueError("FP8 warps must be 4/8 and stages must be 1..4")
    if bn < 32 or bn & (bn - 1) or bk < 32 or bk & (bk - 1):
        raise ValueError("FP8 BLOCK_N/BLOCK_K must be powers of two >=32")
    if bk % 32 or (agroup and (agroup != 128 or bk > 128 or 128 % bk)):
        raise ValueError("unsupported FP8 block/activation-group combination")
    n = w.shape[-1]
    k = x.shape[-1]
    if bm == 16:
        n = unpadded_N or n
        k = unpadded_K or k
    if k % 32 or (apply_swiglu and n % 2):
        raise NotImplementedError("MXFP4 adapter requires K divisible by32 and paired gate/up rows")
    nout = n // 2 if apply_swiglu else n
    m = x.shape[0] if gather_indx is None else gather_indx.numel()
    y = torch.empty((1, m, nout), device=x.device, dtype=out_dtype)
    xq, xs = quantize_activations(x, agroup)
    expt = routing_data.expt_data
    grid_m = expt.block_pid_map.numel()
    grid_n = triton.cdiv(n, bn)
    _projection[(grid_m * grid_n,)](
        xq, xs, raw, scales, refs, gather_indx, expt.hist,
        expt.token_offs_raw, expt.token_offs_pad, expt.block_pid_map, expert_map, gammas, y,
        *raw.stride(), *scales.stride(), raw.shape[1], k, x.shape[1], nout,
        routing_data.n_expts_act, xs.shape[1], gather_indx is not None,
        expert_map is not None, gammas is not None, apply_swiglu, alpha,
        limit is not None, 0.0 if limit is None else limit, swiglu_add_residual,
        agroup, bm, bn, bk, grid_n, expt.hist.numel(), ".cg" if bm == 16 else "",
        num_warps=num_warps, num_stages=num_stages,
        matrix_instr_nonkdim=16, kpack=2,
    )
    if os.environ.get("MXFP4_FP8_AUTO_TILES") == "1":
        tile_key = (bm, apply_swiglu)
        if tile_key not in _TILE_LOGGED:
            print(f"[MXFP4_FP8_AUTO] launch projection={'w13' if apply_swiglu else 'w2'} "
                  f"block_m={bm} block_n={bn} block_k={bk} warps={num_warps} stages={num_stages}",
                  flush=True)
            _TILE_LOGGED.add(tile_key)
    from aiter.ops.triton.moe.reduce import reduce_grouped
    grouped = None if scatter_indx is None else scatter_indx.view(-1, routing_data.n_expts_act)
    valid = None if gate_valid is None or grouped is None else gate_valid.view_as(grouped)
    final = None
    if grouped is not None:
        final = torch.empty((grouped.shape[0], nout), device=x.device, dtype=out_dtype)
    return reduce_grouped(y, grouped, final, out_dtype=out_dtype, indx_valid=valid)


def install():
    """Replace only the requested AITER entry point; native function is retained."""
    global _ORIGINAL
    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as module
    if module.moe_gemm_a16w4 is not moe_gemm_a16w4:
        _ORIGINAL = module.moe_gemm_a16w4
        module.moe_gemm_a16w4 = moe_gemm_a16w4
    return moe_gemm_a16w4


def register_native(function):
    """Register the original callback when an external sitecustomize patches it."""
    global _ORIGINAL
    if function is moe_gemm_a16w4:
        raise ValueError("native callback cannot be the candidate wrapper")
    _ORIGINAL = function
