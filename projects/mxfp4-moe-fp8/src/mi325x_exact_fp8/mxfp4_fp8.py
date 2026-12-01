"""gfx942 MXFP4 -> FP8 MoE helper with exact row-level exponent folding.

Raw checkpoint storage stays E2M1 nibbles plus K32 E8M0 block scales. When each
row's E8M0 span is <= 11, block scales fold losslessly into E4M3FNUZ normal
exponents and a single per-row FP32 reference scale is applied at the output.
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class PreparedWeights:
    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    r13: torch.Tensor
    r2: torch.Tensor
    gate_up_interleaved: bool = False


def prepare_weights(raw_w13, scale13, raw_w2, scale2, *, mode="row",
                    gate_up_interleaved=False):
    """Prepare channel reference exponents outside all timed/captured calls.

    W13 is [E,2I,H/2], concat gate/up unless gate_up_interleaved=True.
    W2 is [E,H,I/2]. Scales are [E,N,K/32]. Strided weight views are allowed.
    Original tensors are retained unchanged; only [E,N] reference metadata is
    allocated. Normal-only coverage is required in this first prototype.
    """
    if mode != "row":
        raise ValueError("only exact normal row exponent folding is implemented")
    refs = []
    for w, s in ((raw_w13, scale13), (raw_w2, scale2)):
        if w.dtype != torch.uint8 or s.dtype != torch.uint8 or w.ndim != 3:
            raise TypeError("weights and E8M0 scales must be rank-3 uint8")
        if w.shape[2] % 16:
            raise ValueError("packed MXFP4 K dimension must contain complete K32 groups")
        if tuple(s.shape) != (*w.shape[:2], w.shape[2] // 16):
            raise ValueError(f"weight/scale shape mismatch: {w.shape}, {s.shape}")
        hi = s.amax(dim=-1).to(torch.int32)
        lo = s.amin(dim=-1).to(torch.int32)
        if bool((hi == 255).any()):
            raise ValueError("E8M0 NaN scale code is unsupported")
        span = int((hi - lo).amax())
        if span > 11:
            raise ValueError(f"normal-only exponent folding needs span <=11, got {span}")
        ref = (hi - 127 - 5).contiguous()
        if int(ref.amin()) < -126 or int(ref.amax()) > 127:
            raise ValueError("channel reference scale must be normal FP32")
        refs.append(ref)
    if raw_w13.shape[0] != raw_w2.shape[0]:
        raise ValueError("expert counts differ")
    if raw_w13.shape[1] != 4 * raw_w2.shape[2]:
        raise ValueError("W13/W2 intermediate dimensions differ")
    if raw_w13.shape[2] * 2 != raw_w2.shape[1]:
        raise ValueError("W13/W2 hidden dimensions differ")
    return PreparedWeights(raw_w13, scale13, raw_w2, scale2, *refs,
                           gate_up_interleaved=gate_up_interleaved)


@triton.jit
def _quantize_rows(X, Q, S, K: tl.constexpr, GROUP: tl.constexpr,
                   GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    kk = group * GROUP + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * K + kk, kk < K, 0).to(tl.float32)
    amax = tl.max(tl.abs(x), 0)
    scale = tl.maximum(amax, 1.0e-10) / 240.0
    q = tl.minimum(tl.maximum(x / scale, -240.0), 240.0).to(tl.float8e4b8)
    tl.store(Q + row.to(tl.int64) * K + kk, q, kk < K)
    tl.store(S + row.to(tl.int64) * GROUPS + group, scale)


def quantize_activations(x, activation_group=0):
    if x.ndim != 2 or not x.is_contiguous():
        raise ValueError("activations must be contiguous [M,K]")
    if activation_group not in (0, 128):
        raise ValueError("activation_group must be 0 (per token) or 128")
    k = x.shape[1]
    group = k if activation_group == 0 else 128
    groups = triton.cdiv(k, group)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fnuz)
    s = torch.empty((x.shape[0], groups), dtype=torch.float32, device=x.device)
    _quantize_rows[(x.shape[0], groups)](
        x, q, s, k, group, groups, triton.next_power_of_2(group),
        num_warps=4 if group <= 2048 else 8,
    )
    return q, s


@triton.jit
def _decode_normal(W, S, R, expert, rows, kbase,
                   WSE: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
                   SSE: tl.constexpr, SSN: tl.constexpr, SSK: tl.constexpr,
                   N: tl.constexpr, K: tl.constexpr,
                   BN: tl.constexpr, BK: tl.constexpr):
    kk = kbase + tl.arange(0, BK)
    packed = tl.load(W + expert.to(tl.int64) * WSE
                     + rows.to(tl.int64)[:, None] * WSN
                     + (kk.to(tl.int64)[None, :] // 2) * WSK,
                     (rows[:, None] < N) & (kk[None, :] < K), 0)
    code = (packed.to(tl.int32) >> ((kk[None, :] & 1) * 4)) & 15
    mag = code & 7
    groups = kbase // 32 + tl.arange(0, BK // 32)
    exponents = tl.load(S + expert.to(tl.int64) * SSE
                        + rows.to(tl.int64)[:, None] * SSN
                        + groups.to(tl.int64)[None, :] * SSK,
                        (rows[:, None] < N) & (groups[None, :] * 32 < K), 127)
    ref = tl.load(R + expert.to(tl.int64) * N + rows, rows < N, 0)
    delta = exponents.to(tl.int32) - 127 - ref[:, None]
    delta = tl.broadcast_to(delta[:, :, None], (BN, BK // 32, 32)).reshape(BN, BK)
    # FNUZ E4M3 bias is 8. E2M1's sole subnormal (.5) needs a special case.
    bits = tl.where(mag == 1, 0x38, 0x38 + (mag << 2)) + (delta << 3)
    bits = tl.where(mag == 0, 0, bits | ((code & 8) << 4))
    # In particular, E2M1 negative zero becomes +0, never FNUZ 0x80 (NaN).
    fp8 = bits.to(tl.uint8).to(tl.float8e4b8, bitcast=True)
    return fp8, ref


@triton.jit
def _moe_stage1(X, XS, W, WS, WR, Gather, Hist, Offs, Map, H,
                WSE: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
                SSE: tl.constexpr, SSN: tl.constexpr, SSK: tl.constexpr,
                I: tl.constexpr, K: tl.constexpr, TOPK: tl.constexpr,
                AGROUP: tl.constexpr, XGROUPS: tl.constexpr,
                INTERLEAVED: tl.constexpr, LIMIT: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    desc = tl.load(Map + tl.program_id(0))
    if desc == -1:
        return
    expert = desc & 65535
    block = desc >> 16
    count = tl.load(Hist + expert)
    start = tl.load(Offs + expert)
    mm = block * BM + tl.arange(0, BM)
    route = tl.load(Gather + start + mm, mm < count, 0).to(tl.int32)
    source_rows = route // TOPK
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    if INTERLEAVED:
        gate_rows = nn * 2
        up_rows = nn * 2 + 1
    else:
        gate_rows = nn
        up_rows = nn + I
    rg = tl.load(WR + expert.to(tl.int64) * (2 * I) + gate_rows,
                 gate_rows < 2 * I, 0)
    ru = tl.load(WR + expert.to(tl.int64) * (2 * I) + up_rows,
                 up_rows < 2 * I, 0)
    accg = tl.zeros((BM, BN), tl.float32)
    accu = tl.zeros((BM, BN), tl.float32)
    for kb in range(tl.cdiv(K, BK)):
        kk = kb * BK + tl.arange(0, BK)
        a = tl.load(X + source_rows.to(tl.int64)[:, None] * K + kk[None, :],
                    (mm[:, None] < count) & (kk[None, :] < K), 0.0)
        wg, _unused_rg = _decode_normal(W, WS, WR, expert, gate_rows, kb * BK,
                                WSE, WSN, WSK, SSE, SSN, SSK, 2 * I, K, BN, BK)
        wu, _unused_ru = _decode_normal(W, WS, WR, expert, up_rows, kb * BK,
                                WSE, WSN, WSK, SSE, SSN, SSK, 2 * I, K, BN, BK)
        if AGROUP == 0:
            accg = tl.dot(a, tl.trans(wg), accg)
            accu = tl.dot(a, tl.trans(wu), accu)
        else:
            s = tl.load(XS + source_rows.to(tl.int64) * XGROUPS + (kb * BK) // AGROUP,
                        mm < count, 0)
            accg += tl.dot(a, tl.trans(wg)) * s[:, None]
            accu += tl.dot(a, tl.trans(wu)) * s[:, None]
    sg = ((rg + 127) << 23).to(tl.float32, bitcast=True)
    su = ((ru + 127) << 23).to(tl.float32, bitcast=True)
    if AGROUP == 0:
        sa = tl.load(XS + source_rows, mm < count, 0)
        accg *= sa[:, None]
        accu *= sa[:, None]
    gate = accg * sg[None, :]
    up = accu * su[None, :]
    gate = tl.minimum(gate, LIMIT)
    up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    hidden = gate / (1.0 + tl.exp(-gate)) * up
    tl.store(H + (start + mm).to(tl.int64)[:, None] * I + nn[None, :], hidden,
             (mm[:, None] < count) & (nn[None, :] < I))


@triton.jit
def _moe_stage2(X, XS, W, WS, WR, Gather, Hist, Offs, Map, Gammas, Y,
                WSE: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
                SSE: tl.constexpr, SSN: tl.constexpr, SSK: tl.constexpr,
                N: tl.constexpr, K: tl.constexpr,
                AGROUP: tl.constexpr, XGROUPS: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    desc = tl.load(Map + tl.program_id(0))
    if desc == -1:
        return
    expert = desc & 65535
    block = desc >> 16
    count = tl.load(Hist + expert)
    start = tl.load(Offs + expert)
    mm = block * BM + tl.arange(0, BM)
    route = tl.load(Gather + start + mm, mm < count, 0).to(tl.int32)
    source_rows = start + mm
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    ref = tl.load(WR + expert.to(tl.int64) * N + nn, nn < N, 0)
    acc = tl.zeros((BM, BN), tl.float32)
    for kb in range(tl.cdiv(K, BK)):
        kk = kb * BK + tl.arange(0, BK)
        a = tl.load(X + source_rows.to(tl.int64)[:, None] * K + kk[None, :],
                    (mm[:, None] < count) & (kk[None, :] < K), 0.0)
        w, _unused_ref = _decode_normal(W, WS, WR, expert, nn, kb * BK,
                                WSE, WSN, WSK, SSE, SSN, SSK, N, K, BN, BK)
        if AGROUP == 0:
            acc = tl.dot(a, tl.trans(w), acc)
        else:
            sa = tl.load(XS + source_rows.to(tl.int64) * XGROUPS + (kb * BK) // AGROUP,
                         mm < count, 0)
            acc += tl.dot(a, tl.trans(w)) * sa[:, None]
    sw = ((ref + 127) << 23).to(tl.float32, bitcast=True)
    if AGROUP == 0:
        sa = tl.load(XS + source_rows, mm < count, 0)
        acc *= sa[:, None]
    gamma = tl.load(Gammas + route, mm < count, 0).to(tl.float32)
    result = acc * sw[None, :] * gamma[:, None]
    tl.store(Y + route.to(tl.int64)[:, None] * N + nn[None, :], result,
             (mm[:, None] < count) & (nn[None, :] < N))


@triton.jit
def _reduce_routes(Y, Out, N: tl.constexpr, TOPK: tl.constexpr,
                   TOPK_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    nn = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    top = tl.arange(0, TOPK_PAD)
    value = tl.load(Y + (row.to(tl.int64) * TOPK + top[:, None]) * N + nn[None, :],
                    (top[:, None] < TOPK) & (nn[None, :] < N), 0).to(tl.float32)
    tl.store(Out + row.to(tl.int64) * N + nn, tl.sum(value, 0), nn < N)


@triton.jit
def _histogram(Ids, Hist, R: tl.constexpr, E: tl.constexpr,
               BINS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Ids + r, r < R, BINS).to(tl.int32)
    counts = tl.histogram(expert, BINS)
    ee = tl.arange(0, BINS)
    tl.atomic_add(Hist + ee, counts, ee < E)


@triton.jit
def _block_map(Offsets, Map, E: tl.constexpr, BINS: tl.constexpr):
    block = tl.program_id(0)
    ee = tl.arange(0, BINS)
    lo = tl.load(Offsets + ee, ee < E, 2147483647)
    hi = tl.load(Offsets + ee + 1, ee < E, 2147483647)
    match = (block >= lo) & (block < hi) & (ee < E)
    expert = tl.sum(tl.where(match, ee, 0), 0)
    local_block = block - tl.sum(tl.where(match, lo, 0), 0)
    total = tl.load(Offsets + E)
    desc = tl.where(block < total, (local_block << 16) | expert, -1)
    tl.store(Map + block, desc)


def prepare_routing(topk_weights, topk_ids, experts, block_m):
    """Fallback from already chosen routes; no router math is changed.

    Performance comparisons should pass AITER's routing_tuple, so each arm
    includes the same production sorting path rather than this fallback.
    """
    ids = topk_ids.flatten().contiguous()
    r = ids.numel()
    hist = torch.zeros(experts, dtype=torch.int32, device=ids.device)
    _histogram[(triton.cdiv(r, 256),)](
        ids, hist, r, experts, triton.next_power_of_2(experts), 256, num_warps=4)
    gather = torch.argsort(ids, stable=True).to(torch.int32)
    scatter = torch.argsort(gather, stable=True).to(torch.int32)
    zero = torch.zeros(1, dtype=torch.int32, device=ids.device)
    offs = torch.cat((zero, torch.cumsum(hist, 0, dtype=torch.int32)))
    padded = torch.cat((zero, torch.cumsum((hist + block_m - 1) // block_m,
                                          0, dtype=torch.int32)))
    max_blocks = r if r <= experts else triton.cdiv(r - experts + 1, block_m) + experts - 1
    block_map = torch.empty(max_blocks, dtype=torch.int32, device=ids.device)
    _block_map[(max_blocks,)](padded, block_map, experts,
                              triton.next_power_of_2(experts), num_warps=4)
    gammas = topk_weights.flatten()[gather.long()]
    return hist, gather, scatter, gammas, offs, padded, block_map


def fused_moe(a, prepared, topk_weights, topk_ids, *, activation_group=0,
              block_m=16, block_n=64, block_k=128, routing_tuple=None,
              num_warps=4, num_stages=2, limit=10.0):
    """Local MoE, including activation quantization and weighted reduction.

    TOPK weights already include any routed_scaling_factor. This call does
    not renormalize them. Both GEMMs preserve DeepSeek clamp/SiLU semantics.
    routing_tuple follows AITER sort_tokens' seven-item return contract.
    """
    if activation_group not in (0, 128):
        raise ValueError("activation_group must be 0 or 128")
    if block_k % 32 or block_m < 16 or block_n < 16:
        raise ValueError("tile requires BM/BN>=16 and BK divisible by32")
    if activation_group and (block_k > activation_group or activation_group % block_k):
        raise ValueError("group activation requires BK to divide 128")
    m, d = a.shape
    experts = prepared.w13.shape[0]
    inter = prepared.w2.shape[2] * 2
    topk = topk_ids.shape[1]
    if tuple(topk_weights.shape) != (m, topk) or tuple(topk_ids.shape) != (m, topk):
        raise ValueError("routing shape mismatch")
    if not a.is_contiguous() or not topk_weights.is_contiguous():
        raise ValueError("contiguous activation and topk weights required")
    if routing_tuple is None:
        routing_tuple = prepare_routing(topk_weights, topk_ids, experts, block_m)
    hist, gather, _scatter, _gammas, offs, _padded, block_map = routing_tuple
    xq, xs = quantize_activations(a, activation_group)
    h = torch.empty((m * topk, inter), dtype=torch.bfloat16, device=a.device)
    launch = dict(num_warps=num_warps, num_stages=num_stages,
                  matrix_instr_nonkdim=16, kpack=2)
    _moe_stage1[(block_map.numel(), triton.cdiv(inter, block_n))](
        xq, xs, prepared.w13, prepared.s13, prepared.r13,
        gather, hist, offs, block_map, h,
        *prepared.w13.stride(), *prepared.s13.stride(),
        inter, d, topk, activation_group, xs.shape[1],
        prepared.gate_up_interleaved, limit, block_m, block_n, block_k, **launch)
    hq, hs = quantize_activations(h, activation_group)
    y = torch.empty((m * topk, d), dtype=torch.bfloat16, device=a.device)
    _moe_stage2[(block_map.numel(), triton.cdiv(d, block_n))](
        hq, hs, prepared.w2, prepared.s2, prepared.r2,
        gather, hist, offs, block_map, topk_weights, y,
        *prepared.w2.stride(), *prepared.s2.stride(),
        d, inter, activation_group, hs.shape[1], block_m, block_n, block_k, **launch)
    out = torch.empty_like(a)
    _reduce_routes[(m, triton.cdiv(d, 256))](
        y, out, d, topk, triton.next_power_of_2(topk), 256, num_warps=4)
    return out


def mxfp4_moe(a, raw_w13, scale13, raw_w2, scale2, topk_weights, topk_ids, **kwargs):
    """Convenience correctness wrapper; preparation is not timing-safe here."""
    return fused_moe(a, prepare_weights(raw_w13, scale13, raw_w2, scale2),
                     topk_weights, topk_ids, **kwargs)
