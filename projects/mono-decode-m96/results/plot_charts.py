#!/usr/bin/env python3
"""Generate Mono M96 SVG charts (stdlib only)."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

FONT_STACK = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'

BASE_STYLE = f"""<style>
  text {{ font-family: {FONT_STACK}; fill: #1f2937; }}
  .title {{ font-size: 13.5px; font-weight: 700; }}
  .subtitle {{ font-size: 10.5px; fill: #6b7280; }}
  .axis {{ stroke: #6b7280; stroke-width: 1.1; }}
  .axis-label {{ font-size: 10.5px; fill: #4b5563; font-weight: 600; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }}
  .tick {{ font-size: 10.5px; fill: #4b5563; }}
  .note {{ font-size: 10px; fill: #374151; }}
  .val {{ font-size: 10px; font-weight: 600; }}
  .gain {{ font-size: 9.5px; fill: #065f46; font-weight: 700; }}
  .loss {{ font-size: 9.5px; fill: #b91c1c; font-weight: 700; }}
  .seg {{ font-size: 9.5px; fill: #ffffff; font-weight: 600; }}
</style>"""


def _svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        BASE_STYLE,
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]


def _fmt_pct(val: float, decimals: int = 1) -> str:
    s = f"{val:+.{decimals}f}%"
    return s.replace("-", "−")


def generate_fig1_lds_and_ffn() -> None:
    metrics = json.loads((HERE / "metrics.json").read_text())
    W, H = 1020, 390
    svg = _svg_header(W, H)

    # --- Left panel: 64 KiB LDS exact byte budget at M96 ---
    lx0, ly0, lw = 42, 86, 440
    svg.append(f'<text x="{lx0}" y="28" class="title">M96 LDS Exact Ceiling: 65,536 B (64 KiB)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Seam and MoE share LDS via union; M97 exceeds 64 KiB (Seam 65,920 B, MoE 66,048 B)</text>')

    total_b = 65536
    seam_segs = [
        ("red 16 KiB", 16384, "#3b82f6"),
        ("rl (BF16) 24 KiB", 24576, "#0d9488"),
        ("fl 12 KiB", 12288, "#6366f1"),
        ("pl 12 KiB", 12288, "#f59e0b"),
    ]
    moe_segs = [
        ("red 8 KiB", 8192, "#3b82f6"),
        ("tab 9.6 KiB", 9808, "#8b5cf6"),
        ("pair", 384, "#475569"),
        ("stage (down workspace) 47,136 B", 47136, "#dc2626"),
        ("tls+pad", 16, "#334155"),
    ]

    for row_idx, (row_lbl, segs) in enumerate([("K2 Seam (65,536 B)", seam_segs), ("MoE Stage (65,536 B)", moe_segs)]):
        ry = ly0 + row_idx * 92
        svg.append(f'<text x="{lx0}" y="{ry-8}" class="tick" font-weight="700">{row_lbl}</text>')
        cur_x = lx0
        for name, sz, col in segs:
            sw = (sz / total_b) * lw
            svg.append(f'<rect x="{cur_x:.1f}" y="{ry}" width="{sw:.1f}" height="38" fill="{col}" stroke="#ffffff" stroke-width="1" rx="2"/>')
            if sw > 50:
                svg.append(f'<text x="{cur_x+sw/2:.1f}" y="{ry+22.5}" text-anchor="middle" class="seg">{name}</text>')
            cur_x += sw

    lim_x = lx0 + lw
    svg.append(f'<line x1="{lim_x}" y1="{ly0-18}" x2="{lim_x}" y2="{ly0+148}" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{lx0}" y="{ly0+148}" class="subtitle">MoE also packs pair (384 B) and tls + 16 B alignment padding (16 B).</text>')
    svg.append(f'<text x="{lim_x}" y="{ly0+165}" text-anchor="end" class="val" fill="#b91c1c">64 KiB Hardware Limit (65,536 B)</text>')

    # Shared task scheduling callout box
    svg.append(f'<rect x="{lx0}" y="274" width="{lw}" height="88" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+12}" y="294" class="val">TP4 Shared Expert Scheduling (36 tasks per 6-row tile)</text>')
    svg.append(f'<text x="{lx0+12}" y="314" class="note">• M42: 36 × 7 = 252 ≤ 256 CTA (stock 1-pass ceiling; M43 needs 288)</text>')
    svg.append(f'<text x="{lx0+12}" y="333" class="note">• M80: 36 × 14 = 504 ≤ 2 × 256 = 512 CTA (2 passes on 256 CTA)</text>')
    svg.append(f'<text x="{lx0+12}" y="352" class="note">• M96: 36 × 16 = 576 ≤ 2 × 304 = 608 CTA (2 passes on 304 CTA)</text>')

    # --- Right panel: Standalone FFN M96 Ablation ---
    rx0, ry0, rw, rh = 564, 76, 414, 178
    svg.append(f'<text x="{rx0-24}" y="28" class="title">M96 Standalone FFN Ablation (4×MI325X TP4)</text>')
    svg.append(f'<text x="{rx0-24}" y="45" class="subtitle">Synthetic M96 FFN · median of 10 four-rank graph replay windows (lower is better)</text>')

    ymax = 760.0
    for yv in (0, 200, 400, 600):
        yy = ry0 + rh - (yv / ymax) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<text x="{rx0-40}" y="{ry0+rh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {rx0-40} {ry0+rh/2:.1f})">Median Latency (μs)</text>')

    ffn_bars = [
        ("SERIAL288/M96", "FRESH96", "1 down slot · 288 CTA", "#94a3b8"),
        ("SDL288/M96", "SDL288", "Int16 route + 2 slots", "#2563eb"),
        ("SDL304/M96", "SDL304", "Same kernel · 304 CTA", "#0d9488"),
    ]
    bw = 66
    step = rw / len(ffn_bars)
    for i, (record, label, detail, col) in enumerate(ffn_bars):
        v = metrics["FFN"][record]["median_us"]
        cx = rx0 + i * step + step / 2
        bh = (v / ymax) * rh
        by = ry0 + rh - bh
        svg.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" class="val">{v:.1f} μs</text>')
        if i > 0:
            prev_us = metrics["FFN"][ffn_bars[i - 1][0]]["median_us"]
            delta_pct = _fmt_pct(100 * (v / prev_us - 1), 2)
            svg.append(f'<text x="{cx:.1f}" y="{by+18:.1f}" text-anchor="middle" class="seg">{delta_pct}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="tick" font-weight="700">{label}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+30}" text-anchor="middle" class="subtitle">{detail}</text>')

    # Design takeaway box (purely kernel ablation, no premature E2E)
    svg.append(f'<rect x="{rx0-24}" y="298" width="{rw+24}" height="64" fill="#ecfdf5" stroke="#6ee7b7" rx="6"/>')
    svg.append(f'<text x="{rx0-12}" y="318" class="val" fill="#065f46">Design Isolation on M96 FFN (Bitwise-Matched Outputs):</text>')
    svg.append(f'<text x="{rx0-12}" y="336" class="note">• Int16 route + 2nd down slot (FRESH96 → SDL288): −10.03% median latency</text>')
    svg.append(f'<text x="{rx0-12}" y="353" class="note">• Grid 288 → 304 CTA (SDL288 → SDL304): −0.61% FFN, +3.1 pp C96 E2E</text>')

    svg.append("</svg>")
    (HERE / "fig1_mono_m96_lds_and_ffn.svg").write_text("\n".join(svg))


def generate_fig2_aggregated_serving() -> None:
    sweep = {}
    with (HERE / "mono_threshold_summary.csv").open() as f:
        for r in csv.DictReader(f):
            sweep[(r["variant"], int(r["concurrency"]))] = r

    metrics = json.loads((HERE / "metrics.json").read_text())
    srv = {
        row["variant"]: row for row in metrics["service_arms"]
        if row["job_id"] == "3877" and row["concurrency"] == 96
    }

    W, H = 1040, 405
    svg = _svg_header(W, H)

    # --- Left panel: 8K/512 Threshold Sweep (C42 - C96) ---
    lx0, ly0, lw, lh = 68, 72, 430, 224
    ymin, ymax = 800.0, 1340.0

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="36" y="28" class="title">Aggregated 8K/512 Threshold Sweep (4×MI325X TP4)</text>')
    svg.append(f'<text x="36" y="45" class="subtitle">Stock drops off M42 at C48 (1.3% mono hit); SDL304 sustains 100% hit (C96: 2 rounds)</text>')

    for yv in (800, 900, 1000, 1100, 1200, 1300):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<text x="20" y="{ly0+lh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 20 {ly0+lh/2:.1f})">Output Throughput (tok/s)</text>')

    cs = [42, 48, 80, 96]
    gw = lw / len(cs)
    bw = 34
    for gi, c in enumerate(cs):
        gx = lx0 + gi * gw + gw / 2
        sv = float(sweep[("stock", c)]["output_token_s"])
        kv = float(sweep[("sdl304", c)]["output_token_s"])
        stpot = float(sweep[("stock", c)]["median_tpot_ms"])
        ktpot = float(sweep[("sdl304", c)]["median_tpot_ms"])
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+17}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+31}" text-anchor="middle" class="subtitle">{stpot:.1f}→{ktpot:.1f} ms</text>')

        for ai, (v, col) in enumerate([(sv, "#64748b"), (kv, "#0d9488")]):
            bx = gx + (ai - 0.5) * (bw + 6) - bw / 2
            by = ly_of(v)
            bh = ly0 + lh - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
            if ai == 1:
                pct = (kv / sv - 1.0) * 100
                svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{_fmt_pct(pct, 1)}</text>')

    svg.append(f'<rect x="{lx0}" y="352" width="11" height="11" fill="#64748b" rx="2"/>')
    svg.append(f'<text x="{lx0+16}" y="361" class="tick">Stock Mono (M≤42)</text>')
    svg.append(f'<rect x="{lx0+150}" y="352" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{lx0+166}" y="361" class="tick">SDL304 (M≤96, 100% hit)</text>')
    svg.append(f'<text x="{lx0}" y="381" class="subtitle">Sub-labels under C42–C96 show median TPOT (Stock → SDL304)</text>')

    # --- Right panel: Aggregated 8K/1K C96 TPOT & Throughput Summary ---
    rx0, ry0, rw, rh = 576, 72, 424, 185
    svg.append(f'<text x="{rx0-24}" y="28" class="title">Aggregated 8K/1K High-Concurrency C96 (3×384 Reqs)</text>')
    svg.append(f'<text x="{rx0-24}" y="45" class="subtitle">Matched 4×MI325X TP4 run (0 failures); pooled P90/P99 TPOT across 1,152 requests</text>')

    tpot_ymax = 64.0
    for yv in (0, 15, 30, 45, 60):
        yy = ry0 + rh - (yv / tpot_ymax) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<text x="{rx0-38}" y="{ry0+rh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {rx0-38} {ry0+rh/2:.1f})">TPOT Latency (ms)</text>')

    tpot_groups = [
        ("Mean TPOT", srv["ON"]["mean_tpot_ms"], srv["SDL304"]["mean_tpot_ms"]),
        ("P90 TPOT", srv["ON"]["p90_tpot_ms"], srv["SDL304"]["p90_tpot_ms"]),
        ("P99 TPOT", srv["ON"]["p99_tpot_ms"], srv["SDL304"]["p99_tpot_ms"]),
    ]
    tgw = rw / len(tpot_groups)
    tbw = 38
    for gi, (lbl, sv, kv) in enumerate(tpot_groups):
        gx = rx0 + gi * tgw + tgw / 2
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        for ai, (v, col) in enumerate([(sv, "#64748b"), (kv, "#0d9488")]):
            bx = gx + (ai - 0.5) * (tbw + 8) - tbw / 2
            by = ry0 + rh - (v / tpot_ymax) * rh
            bh = ry0 + rh - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{tbw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+tbw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
            if ai == 1:
                pct = (kv / sv - 1.0) * 100
                svg.append(f'<text x="{bx+tbw/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{_fmt_pct(pct, 1)}</text>')

    # Throughput + Aggregated Memory bottleneck callout
    s_tps, k_tps = srv["ON"]["output_throughput"], srv["SDL304"]["output_throughput"]
    tps_pct = (k_tps / s_tps - 1.0) * 100
    svg.append(f'<rect x="{rx0-24}" y="290" width="{rw+24}" height="92" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{rx0-12}" y="310" class="val" fill="#065f46">8K/1K C96 Throughput &amp; Aggregated Trade-Off:</text>')
    svg.append(f'<text x="{rx0-12}" y="329" class="note">• Output throughput: {s_tps:.2f} → {k_tps:.2f} tok/s ({_fmt_pct(tps_pct, 2)}) · Mean TTFT +0.51%</text>')
    svg.append(f'<text x="{rx0-12}" y="348" class="note">• Aggregated must retain dual weights for prefill/fallback: 165.81 GiB/GPU</text>')
    svg.append(f'<text x="{rx0-12}" y="367" class="note">• Remaining KV budget drops to 53.24 GiB/GPU → motivates Decode-only dedup</text>')

    svg.append("</svg>")
    (HERE / "fig2_mono_aggregated_serving.svg").write_text("\n".join(svg))


def generate_fig3_dedup_and_decode_only() -> None:
    mem = {}
    with (HERE / "mono_dedup_memory_kv.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["tp_rank"]) == 0:
                mem[r["arm"]] = r

    comp = {}
    with (HERE / "mono_decodebench_comparisons.csv").open() as f:
        for r in csv.DictReader(f):
            comp[(r["comparison"], int(r["concurrency"]))] = r

    press = {}
    with (HERE / "mono_pd_320k_pressure_summary.csv").open() as f:
        for r in csv.DictReader(f):
            press[r["arm"]] = r

    W, H = 1080, 425
    svg = _svg_header(W, H)

    # --- Left panel: TP0 Memory Breakdown + Real 1P1D 320K Callout ---
    lx0, ly0, lw = 36, 72, 476
    svg.append(f'<text x="{lx0}" y="28" class="title">Decode-Only Weight Dedup: VRAM &amp; KV Budget (TP4)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Same 0.32 image (GiB/GPU, TP0); Dedup frees 93.23 GiB/GPU (+22.8 GiB KV vs No Mono)</text>')

    max_gib = 232.0
    bar_x = lx0 + 132
    bar_w = lw - 134
    arm_defs = [
        ("A", "No Mono (TP4)", "#64748b"),
        ("B", "SDL304 (Dual Weights)", "#dc2626"),
        ("C", "SDL304 Dedup", "#0d9488"),
    ]
    for i, (arm, lbl, kv_col) in enumerate(arm_defs):
        r = mem[arm]
        wt = float(r["weights_plus_non_torch_gib"])
        kv = float(r["available_kv_gib"])
        toks_m = int(r["gpu_kv_cache_tokens"]) / 1e6
        cy = ly0 + i * 62
        svg.append(f'<text x="{bar_x-8}" y="{cy+22}" text-anchor="end" class="tick" font-weight="700">{lbl}</text>')
        w_wt = (wt / max_gib) * bar_w
        w_kv = (kv / max_gib) * bar_w
        svg.append(f'<rect x="{bar_x}" y="{cy+4}" width="{w_wt:.1f}" height="28" fill="#475569" rx="2"/>')
        svg.append(f'<rect x="{bar_x+w_wt+2:.1f}" y="{cy+4}" width="{w_kv:.1f}" height="28" fill="{kv_col}" rx="2"/>')
        if w_wt > 52:
            svg.append(f'<text x="{bar_x+w_wt/2:.1f}" y="{cy+21.5}" text-anchor="middle" class="seg">{wt:.1f} GiB</text>')
        if w_kv > 52:
            svg.append(f'<text x="{bar_x+w_wt+2+w_kv/2:.1f}" y="{cy+21.5}" text-anchor="middle" class="seg">{kv:.1f} GiB KV</text>')
        extra = " (+18.6% vs No Mono, 2.73× vs Dual)" if arm == "C" else ""
        svg.append(f'<text x="{bar_x}" y="{cy+46}" class="subtitle">KV capacity: {toks_m:.2f}M tokens{extra}</text>')

    # Complete 1-to-1 legend matching all 4 bar fill colors
    ly_leg = 266
    legend_left = [
        (0, "#475569", "Weights + Non-Torch"),
        (134, "#64748b", "KV (No Mono)"),
        (236, "#dc2626", "KV (Dual Weights)"),
        (356, "#0d9488", "KV (Dedup)"),
    ]
    for dx, col, lbl in legend_left:
        svg.append(f'<rect x="{lx0+dx}" y="{ly_leg}" width="10" height="10" fill="{col}" rx="2"/>')
        svg.append(f'<text x="{lx0+dx+14}" y="{ly_leg+9}" class="tick">{lbl}</text>')

    # Real 1P1D 320K Pressure Callout (explicit arm names, no ambiguous "B")
    pa, pb, pd = press["A"], press["B_stock"], press["C"]
    p_tps_vs_a = (float(pd["d_generation_window_tokens_s"]) / float(pa["d_generation_window_tokens_s"]) - 1.0) * 100
    p_tps_vs_b = (float(pd["d_generation_window_tokens_s"]) / float(pb["d_generation_window_tokens_s"]) - 1.0) * 100
    p_tpot_vs_a = (float(pd["d_mean_tpot_ms"]) / float(pa["d_mean_tpot_ms"]) - 1.0) * 100
    p_tpot_vs_b = (float(pd["d_mean_tpot_ms"]) / float(pb["d_mean_tpot_ms"]) - 1.0) * 100
    svg.append(f'<rect x="{lx0}" y="294" width="{lw}" height="108" fill="#ecfdf5" stroke="#6ee7b7" rx="6"/>')
    svg.append(f'<text x="{lx0+12}" y="313" class="val" fill="#065f46">Real 1P1D (TP4+TP4) Pressure (320 Ki/8 Ki, C96, 96/96 Reqs):</text>')
    svg.append(f'<text x="{lx0+12}" y="333" class="note">• Peak KV: No Mono {float(pa["d_kv_peak_percent"]):.1f}% · Stock M42 {float(pb["d_kv_peak_percent"]):.2f}% (1 preempt) → Dedup {float(pd["d_kv_peak_percent"]):.1f}% (0)</text>')
    svg.append(f'<text x="{lx0+12}" y="352" class="note">• D tok/s: No Mono {float(pa["d_generation_window_tokens_s"]):.0f} · Stock M42 {float(pb["d_generation_window_tokens_s"]):.0f} → Dedup {float(pd["d_generation_window_tokens_s"]):.0f} ({_fmt_pct(p_tps_vs_a)} / {_fmt_pct(p_tps_vs_b)})</text>')
    svg.append(f'<text x="{lx0+12}" y="371" class="note">• D TPOT: No Mono {float(pa["d_mean_tpot_ms"]):.1f} · Stock M42 {float(pb["d_mean_tpot_ms"]):.1f} → Dedup {float(pd["d_mean_tpot_ms"]):.1f} ms ({_fmt_pct(p_tpot_vs_a)} / {_fmt_pct(p_tpot_vs_b)})</text>')
    svg.append(f'<text x="{lx0+12}" y="390" class="subtitle">100% remote KV hit across all 3 arms; Dedup executes 1,286 M96 304-CTA steps</text>')

    # --- Right panel: Pure Decode-Only Throughput (Same-NUMA 0: Stock M42 vs SDL304 Dedup) ---
    rx0, ry0, rw, rh = 594, 72, 452, 232
    ymin, ymax = 1100.0, 2850.0

    def ry_of(v: float) -> float:
        return ry0 + (ymax - v) / (ymax - ymin) * rh

    svg.append(f'<text x="{rx0-34}" y="28" class="title">Pure Decode-Only Throughput (8K/512, Same-NUMA 0)</text>')
    svg.append(f'<text x="{rx0-34}" y="45" class="subtitle">DecodeBenchConnector (0 failures); C80/C96 execute 100% 304-CTA path</text>')

    for yv in (1200, 1500, 1800, 2100, 2400, 2700):
        yy = ry_of(yv)
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<text x="{rx0-44}" y="{ry0+rh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {rx0-44} {ry0+rh/2:.1f})">Output Throughput (tok/s)</text>')

    cs = [42, 48, 80, 96]
    gw = rw / len(cs)
    bw = 36
    for gi, c in enumerate(cs):
        gx = rx0 + gi * gw + gw / 2
        r_cb = comp[("same_numa0_C_vs_B", c)]
        r_ca = comp[("same_numa1_C_vs_A", c)]
        vb = float(r_cb["reference_server_decode_step_window_output_tokens_s"])
        vc = float(r_cb["candidate_server_decode_step_window_output_tokens_s"])
        tb = float(r_cb["reference_server_mean_tpot_ms"])
        tc = float(r_cb["candidate_server_mean_tpot_ms"])
        pct_cb = float(r_cb["server_decode_step_window_output_tokens_s_change_pct"])
        pct_ca = float(r_ca["server_decode_step_window_output_tokens_s_change_pct"])

        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+31}" text-anchor="middle" class="subtitle">{tb:.1f}→{tc:.1f} ms</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+44}" text-anchor="middle" class="subtitle" font-size="9.5">vs A {_fmt_pct(pct_ca, 1)}</text>')

        for ai, (v, col) in enumerate([(vb, "#64748b"), (vc, "#0d9488")]):
            bx = gx + (ai - 0.5) * (bw + 6) - bw / 2
            by = ry_of(v)
            bh = ry0 + rh - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
            if ai == 1:
                svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{_fmt_pct(pct_cb, 1)}</text>')

    svg.append(f'<rect x="{rx0}" y="370" width="11" height="11" fill="#64748b" rx="2"/>')
    svg.append(f'<text x="{rx0+16}" y="379" class="tick">Stock M42 (NUMA 0)</text>')
    svg.append(f'<rect x="{rx0+156}" y="370" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{rx0+172}" y="379" class="tick">SDL304 Dedup (NUMA 0)</text>')
    svg.append(f'<text x="{rx0}" y="399" class="subtitle">Top green = Same-NUMA 0 gain vs Stock M42; bottom = mean TPOT &amp; Same-NUMA 1 vs No Mono (A)</text>')

    svg.append("</svg>")
    (HERE / "fig3_mono_dedup_and_decode_only.svg").write_text("\n".join(svg))


def generate_fig4_longctx_and_dedup() -> None:
    c96_8k = {}
    with (HERE / "mono_decodebench_comparisons.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["concurrency"]) == 96 and r["comparison"] == "same_numa1_C_vs_A":
                c96_8k = r

    long_ca = {}
    long_cb = {}
    with (HERE / "mono_decodebench_longctx_comparisons.csv").open() as f:
        for r in csv.DictReader(f):
            il = int(r["input_len"])
            if r["comparison"] == "same_numa1_C_vs_A":
                long_ca[il] = r
            elif r["comparison"] == "same_numa0_C_vs_B_sdl304":
                long_cb[il] = r

    W, H = 1080, 415
    svg = _svg_header(W, H)

    # --- Left panel: C96 Context Scaling (8K -> 544K, Same-NUMA 1: No Mono vs SDL304 Dedup) ---
    lx0, ly0, lw, lh = 68, 72, 448, 232
    ymax, ymin = 2850.0, 800.0

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="36" y="28" class="title">C96 Pure Decode Context Scaling (8K → 544K, Same-NUMA 1)</text>')
    svg.append(f'<text x="36" y="45" class="subtitle">SDL304 Dedup vs No Mono: +22.7% at 8K; widens +20.6% → +26.8% over 32K–544K (544K: 1 round)</text>')

    for yv in (800, 1200, 1600, 2000, 2400, 2800):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<text x="20" y="{ly0+lh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 20 {ly0+lh/2:.1f})">Output Throughput (tok/s)</text>')

    pts_meta = [
        ("8K", float(c96_8k["reference_server_decode_step_window_output_tokens_s"]), float(c96_8k["candidate_server_decode_step_window_output_tokens_s"]), float(c96_8k["server_decode_step_window_output_tokens_s_change_pct"])),
        ("32K", float(long_ca[32768]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[32768]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[32768]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("64K", float(long_ca[65536]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[65536]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[65536]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("128K", float(long_ca[131072]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[131072]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[131072]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("256K", float(long_ca[262144]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[262144]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[262144]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("544K", float(long_ca[557056]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[557056]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[557056]["server_decode_step_window_output_tokens_s_change_pct"])),
    ]
    xs = [lx0 + 28 + i * ((lw - 64) / (len(pts_meta) - 1)) for i in range(len(pts_meta))]
    poly_a = " ".join(f"{xs[i]:.1f},{ly_of(p[1]):.1f}" for i, p in enumerate(pts_meta))
    poly_c = " ".join(f"{xs[i]:.1f},{ly_of(p[2]):.1f}" for i, p in enumerate(pts_meta))
    svg.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2.4" points="{poly_a}"/>')
    svg.append(f'<polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{poly_c}"/>')

    # Carefully offset steep slope labels to the upper-right so zero text touches the curve
    c_offsets = [(0, -10, "middle"), (0, -10, "middle"), (4, -10, "middle"), (8, -11, "start"), (8, -10, "start"), (8, -8, "start")]
    a_offsets = [(0, 15, "middle"), (0, 15, "middle"), (-4, 15, "middle"), (-6, 15, "end"), (-6, 15, "end"), (0, 15, "middle")]
    for i, (lbl, va, vc, pct) in enumerate(pts_meta):
        px = xs[i]
        ya, yc = ly_of(va), ly_of(vc)
        svg.append(f'<circle cx="{px:.1f}" cy="{ya:.1f}" r="4.2" fill="#64748b" stroke="#ffffff" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{px:.1f}" cy="{yc:.1f}" r="4.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.2"/>')
        cdx, cdy, canch = c_offsets[i]
        adx, ady, aanch = a_offsets[i]
        svg.append(f'<text x="{px+cdx:.1f}" y="{yc+cdy:.1f}" text-anchor="{canch}" class="gain">{_fmt_pct(pct, 1)}</text>')
        svg.append(f'<text x="{px+adx:.1f}" y="{ya+ady:.1f}" text-anchor="{aanch}" class="subtitle">{va:.0f}</text>')
        svg.append(f'<text x="{px:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')

    svg.append(f'<line x1="{lx0}" y1="346" x2="{lx0+20}" y2="346" stroke="#0d9488" stroke-width="2.6"/>')
    svg.append(f'<text x="{lx0+26}" y="350" class="tick">SDL304 Dedup (NUMA 1, 100% 304-CTA)</text>')
    svg.append(f'<line x1="{lx0+262}" y1="346" x2="{lx0+282}" y2="346" stroke="#64748b" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx0+288}" y="350" class="tick">No Mono (TP4, NUMA 1)</text>')
    svg.append(f'<text x="{lx0}" y="372" class="subtitle">Engine mean TPOT reduction widens from −18.8% (32K) to −30.0% (544K: 68.4 → 47.9 ms)</text>')

    # --- Right panel: Weight-Dedup Isolation on NUMA 0 (Peak KV % & Zero Compute Overhead) ---
    rx0, ry0, rw, rh = 594, 72, 452, 232
    kv_ymax = 100.0

    def rky_of(v: float) -> float:
        return ry0 + (kv_ymax - v) / kv_ymax * rh

    svg.append(f'<text x="{rx0-34}" y="28" class="title">Weight-Dedup Isolation: Peak KV Usage (C96, 32K–544K)</text>')
    svg.append(f'<text x="{rx0-34}" y="45" class="subtitle">Same-NUMA 0 SDL304 (Dual Weights vs Dedup): zero throughput cost, 2.73× KV headroom</text>')

    for yv in (0, 20, 40, 60, 80, 100):
        yy = rky_of(yv)
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<text x="{rx0-42}" y="{ry0+rh/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {rx0-42} {ry0+rh/2:.1f})">Peak KV Cache Usage (%)</text>')

    kv_items = [
        ("32K", float(long_cb[32768]["reference_kv_usage_peak"]) * 100, float(long_cb[32768]["candidate_kv_usage_peak"]) * 100, float(long_cb[32768]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("64K", float(long_cb[65536]["reference_kv_usage_peak"]) * 100, float(long_cb[65536]["candidate_kv_usage_peak"]) * 100, float(long_cb[65536]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("128K", float(long_cb[131072]["reference_kv_usage_peak"]) * 100, float(long_cb[131072]["candidate_kv_usage_peak"]) * 100, float(long_cb[131072]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("256K", float(long_cb[262144]["reference_kv_usage_peak"]) * 100, float(long_cb[262144]["candidate_kv_usage_peak"]) * 100, float(long_cb[262144]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("544K", None, float(long_ca[557056]["candidate_kv_usage_peak"]) * 100, None),
    ]
    kgw = rw / len(kv_items)
    kbw = 28
    for gi, (lbl, kv_dual, kv_dedup, tps_diff) in enumerate(kv_items):
        gx = rx0 + gi * kgw + kgw / 2
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+18}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        if tps_diff is not None:
            diff_str = f"Δtps {_fmt_pct(tps_diff, 2)}"
            svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+32}" text-anchor="middle" class="subtitle">{diff_str}</text>')
        else:
            svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+32}" text-anchor="middle" class="loss">Dual OOM</text>')

        # Bar 1: Dual weights (or hatched OOM marker for 544K)
        bx1 = gx - (kbw + 3)
        if kv_dual is not None:
            by1 = rky_of(kv_dual)
            svg.append(f'<rect x="{bx1:.1f}" y="{by1:.1f}" width="{kbw}" height="{ry0+rh-by1:.1f}" fill="#dc2626" rx="2.5"/>')
            svg.append(f'<text x="{bx1+kbw/2:.1f}" y="{by1-5:.1f}" text-anchor="middle" class="val">{kv_dual:.1f}%</text>')
        else:
            svg.append(f'<rect x="{bx1:.1f}" y="{ry0+4:.1f}" width="{kbw}" height="{rh-4:.1f}" fill="#fef2f2" stroke="#dc2626" stroke-dasharray="3,2" rx="2.5"/>')
            svg.append(f'<text x="{bx1+kbw/2:.1f}" y="{ry0-3:.1f}" text-anchor="middle" class="loss">&gt;100%</text>')

        # Bar 2: Dedup
        bx2 = gx + 3
        by2 = rky_of(kv_dedup)
        svg.append(f'<rect x="{bx2:.1f}" y="{by2:.1f}" width="{kbw}" height="{ry0+rh-by2:.1f}" fill="#0d9488" rx="2.5"/>')
        svg.append(f'<text x="{bx2+kbw/2:.1f}" y="{by2-5:.1f}" text-anchor="middle" class="val">{kv_dedup:.1f}%</text>')

    svg.append(f'<rect x="{rx0}" y="352" width="11" height="11" fill="#dc2626" rx="2"/>')
    svg.append(f'<text x="{rx0+16}" y="361" class="tick">SDL304 Dual Weights (25.6M KV)</text>')
    svg.append(f'<rect x="{rx0+214}" y="352" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{rx0+230}" y="361" class="tick">SDL304 Dedup (69.9M KV)</text>')
    svg.append(f'<text x="{rx0}" y="382" class="subtitle">Δtps = Same-NUMA 0 throughput delta (−0.01% to +0.02%); 544K Dedup peak from NUMA 1 run</text>')

    svg.append("</svg>")
    (HERE / "fig4_mono_longctx_and_dedup.svg").write_text("\n".join(svg))


def generate_fig5_k2_profiling_and_ablation() -> None:
    stages = {}
    with (HERE / "mono_k2_stages.csv").open() as f:
        for r in csv.DictReader(f):
            stages[(int(r["M"]), r["stage"])] = r

    ablation = {}
    with (HERE / "mono_k2_ablation.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["m"]) == 96 and r["status"] == "measured":
                ablation[r["candidate"]] = r

    W, H = 1090, 425
    svg = _svg_header(W, H)

    # --- Left panel: K2 Internal Stage Breakdown (M64 vs M96, Ratio=0) ---
    lx0, ly0, lw = 36, 72, 466
    svg.append(f'<text x="{lx0}" y="28" class="title">K2 Internal Stage Breakdown (CTA Median μs, Ratio=0)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">CTAs run concurrently (non-additive); calibrated against uninstrumented K2</text>')

    stage_defs = [
        ("attention_back", "Attention back", "#3b82f6"),
        ("ffn_seam", "FFN seam", "#f59e0b"),
        ("moe_inclusive", "MoE (inclusive)", "#dc2626"),
        ("attention_peer_poll", "Attn peer poll*", "#8b5cf6"),
        ("moe_peer_poll", "MoE peer poll*", "#ec4899"),
    ]
    bar_x = lx0 + 106
    max_bw = 266
    max_us = 520.0

    # Grid & axis for left panel
    plot_h = 226
    for xv in (0, 100, 200, 300, 400, 500):
        xx = bar_x + (xv / max_us) * max_bw
        svg.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0+plot_h}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ly0+plot_h+15}" text-anchor="middle" class="tick">{xv}</text>')
    svg.append(f'<line x1="{bar_x}" y1="{ly0}" x2="{bar_x}" y2="{ly0+plot_h}" class="axis"/>')
    svg.append(f'<line x1="{bar_x}" y1="{ly0+plot_h}" x2="{bar_x+max_bw}" y2="{ly0+plot_h}" class="axis"/>')

    for si, (skey, slbl, col) in enumerate(stage_defs):
        cy = ly0 + 8 + si * 44
        svg.append(f'<text x="{bar_x-8}" y="{cy+18}" text-anchor="end" class="tick" font-weight="600">{slbl}</text>')
        for mi, (m, alpha, tag) in enumerate([(64, "0.45", "M64"), (96, "1.0", "M96")]):
            v = float(stages[(m, skey)]["median_us"])
            w = max((v / max_us) * max_bw, 3.0)
            by = cy + mi * 16
            svg.append(f'<rect x="{bar_x}" y="{by}" width="{w:.1f}" height="13" fill="{col}" fill-opacity="{alpha}" rx="2"/>')
            svg.append(f'<text x="{bar_x+w+5:.1f}" y="{by+10}" class="val">{tag}: {v:.1f} μs</text>')

    # Legend for M64 vs M96 opacity
    svg.append(f'<rect x="{lx0}" y="320" width="12" height="10" fill="#475569" fill-opacity="0.45" rx="2"/>')
    svg.append(f'<text x="{lx0+17}" y="329" class="tick">Lighter bar: M64 (256 CTA)</text>')
    svg.append(f'<rect x="{lx0+174}" y="320" width="12" height="10" fill="#475569" fill-opacity="1.0" rx="2"/>')
    svg.append(f'<text x="{lx0+191}" y="329" class="tick">Solid bar: M96 (304 CTA)</text>')

    m64_f = float(stages[(64, "cta_total")]["formal_k2_us"])
    m64_i = float(stages[(64, "cta_total")]["instrumented_k2_us"])
    m64_o = float(stages[(64, "cta_total")]["overhead_pct"])
    m96_f = float(stages[(96, "cta_total")]["formal_k2_us"])
    m96_i = float(stages[(96, "cta_total")]["instrumented_k2_us"])
    m96_o = float(stages[(96, "cta_total")]["overhead_pct"])

    svg.append(f'<rect x="{lx0}" y="340" width="{lw}" height="68" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+10}" y="358" class="val">Formal vs Instrumented Calibration (4-Rank Max Median):</text>')
    svg.append(f'<text x="{lx0+10}" y="376" class="note">• M64: {m64_f:.1f} vs {m64_i:.1f} μs ({_fmt_pct(m64_o, 2)}) · M96: {m96_f:.1f} vs {m96_i:.1f} μs ({_fmt_pct(m96_o, 2)})</text>')
    svg.append(f'<text x="{lx0+10}" y="394" class="subtitle">*peer poll = thread-0 mailbox wait subset counted inside reduce CTAs</text>')

    # --- Right panel: Mono K2 M96 Multi-Direction Kernel Optimization Ablation ---
    rx0, ry0, rw, rh = 550, 72, 512, 226
    svg.append(f'<text x="{rx0}" y="28" class="title">M96 FFN Kernel Optimization Ablation (Same-NUMA)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">All measured variants pass LDS ≤ 65,536 B, 0 VGPR spill &amp; bitwise check (not merged)</text>')

    items = [
        ("A1 Bit-Repack + B Down-Late", float(ablation["a1-pack-b-down-late"]["speedup_pct"])),
        ("A1 Bit-Repack Only", float(ablation["a1-pack"]["speedup_pct"])),
        ("B Down-Late Only", float(ablation["b-down-late"]["speedup_pct"])),
        ("C Tile Reassign (After Shared)", float(ablation["c-down-after-shared"]["speedup_pct"])),
        ("A1 SWAR v_perm", float(ablation["a1-perm"]["speedup_pct"])),
        ("C Tile Reassign (After Main)", float(ablation["c-down-after-first"]["speedup_pct"])),
        ("A1 E8M0 Fold (FP8 Storage)", float(ablation["a1-fold"]["speedup_pct"])),
    ]
    xmin, xmax = -19.5, 8.5
    r_bar_x0 = rx0 + 184
    r_bar_w = rw - 196

    def rx_of(v: float) -> float:
        return r_bar_x0 + (v - xmin) / (xmax - xmin) * r_bar_w

    zx = rx_of(0.0)
    for xv in (-15, -10, -5, 0, 5):
        xx = rx_of(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{ry0}" x2="{xx:.1f}" y2="{ry0+rh}" class="grid"/>')
        lbl_x = "0%" if xv == 0 else _fmt_pct(xv, 0)
        svg.append(f'<text x="{xx:.1f}" y="{ry0+rh+15}" text-anchor="middle" class="tick">{lbl_x}</text>')
    svg.append(f'<line x1="{zx:.1f}" y1="{ry0}" x2="{zx:.1f}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{r_bar_x0}" y1="{ry0+rh}" x2="{r_bar_x0+r_bar_w}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<text x="{r_bar_x0+r_bar_w/2:.1f}" y="{ry0+rh+31}" text-anchor="middle" class="axis-label">Speedup vs SDL304 (%)</text>')

    row_h = rh / len(items)
    for idx, (name, sp) in enumerate(items):
        cy = ry0 + idx * row_h + row_h / 2
        bh = 18
        svg.append(f'<text x="{r_bar_x0-10}" y="{cy+3.5:.1f}" text-anchor="end" class="tick" font-weight="600">{name}</text>')
        if sp >= 0:
            x1 = zx
            w = rx_of(sp) - zx
            svg.append(f'<rect x="{x1:.1f}" y="{cy-bh/2:.1f}" width="{max(w, 2.5):.1f}" height="{bh}" fill="#0d9488" rx="2.5"/>')
            svg.append(f'<text x="{x1+w+5:.1f}" y="{cy+3.5:.1f}" class="gain">{_fmt_pct(sp, 2)}</text>')
        else:
            x1 = rx_of(sp)
            w = zx - x1
            svg.append(f'<rect x="{x1:.1f}" y="{cy-bh/2:.1f}" width="{max(w, 2.5):.1f}" height="{bh}" fill="#dc2626" rx="2.5"/>')
            if w >= 52:
                svg.append(f'<text x="{x1+w/2:.1f}" y="{cy+3.5:.1f}" text-anchor="middle" class="seg">{_fmt_pct(sp, 2)}</text>')
            else:
                svg.append(f'<text x="{x1-5:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="loss">{_fmt_pct(sp, 2)}</text>')

    svg.append(f'<rect x="{rx0}" y="340" width="{rw}" height="68" fill="#fff7ed" stroke="#fed7aa" rx="6"/>')
    svg.append(f'<text x="{rx0+12}" y="358" class="val" fill="#9a3412">Hardware Attribution Summary (M96 K2, 304 CTA):</text>')
    svg.append(f'<text x="{rx0+12}" y="376" class="note">• All 335 SGPR spills lie outside hot K32 loops; Routed Down tail +40.5% (194 vs 138 μs)</text>')
    svg.append(f'<text x="{rx0+12}" y="394" class="note">• A1 E8M0 Fold: VALU/MFMA −49.4% but traffic +79.5%; A2 rejected by KL gate (0.283 / 0.035)</text>')

    svg.append("</svg>")
    (HERE / "fig5_mono_k2_profiling_and_ablation.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    generate_fig1_lds_and_ffn()
    generate_fig2_aggregated_serving()
    generate_fig3_dedup_and_decode_only()
    generate_fig4_longctx_and_dedup()
    generate_fig5_k2_profiling_and_ablation()
    print("Generated 5 Mono M96 SVGs.")
