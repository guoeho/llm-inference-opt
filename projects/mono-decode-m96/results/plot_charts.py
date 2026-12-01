#!/usr/bin/env python3
"""Generate Mono M96 SVG summary chart (stdlib only)."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def generate_mono_chart() -> None:
    metrics = json.loads((HERE / "metrics.json").read_text())
    W, H = 960, 380
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        '  .title { font-size: 14px; font-weight: 700; }',
        '  .subtitle { font-size: 11px; fill: #6b7280; }',
        '  .axis { stroke: #9ca3af; stroke-width: 1; }',
        '  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }',
        '  .tick { font-size: 11px; fill: #4b5563; }',
        '  .val { font-size: 11px; font-weight: 600; }',
        '  .seg { font-size: 10px; fill: #ffffff; font-weight: 600; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: 64 KiB LDS exact byte budget at M96 ---
    lx0, ly0, lw = 48, 86, 410
    svg.append(f'<text x="{lx0}" y="30" class="title">M96 LDS Hard Budget: 65,536 B / 64 KiB Exact Ceiling</text>')
    svg.append(f'<text x="{lx0}" y="47" class="subtitle">Seam and MoE share LDS. At M97 the seam alone needs 65,920 B.</text>')

    # 65536 B scale line
    total_b = 65536
    # Row 1: K2 Seam (red 16384, rl 24576, fl 12288, pl 12288)
    seam_segs = [
        ("red 16K", 16384, "#3b82f6"),
        ("rl 24K", 24576, "#0d9488"),
        ("fl 12K", 12288, "#6366f1"),
        ("pl 12K", 12288, "#f59e0b"),
    ]
    # Row 2: MoE (red 8192, tab 9808, pair 384, stage-down 47136, tls+pad 16)
    moe_segs = [
        ("red 8K", 8192, "#3b82f6"),
        ("tab 9.6K", 9808, "#8b5cf6"),
        ("pair", 384, "#475569"),
        ("stage (down) 47,136 B", 47136, "#dc2626"),
        ("tls + padding", 16, "#334155"),
    ]

    for row_idx, (row_lbl, segs) in enumerate([("K2 Seam (65,536 B)", seam_segs), ("MoE Stage (65,536 B)", moe_segs)]):
        ry = ly0 + row_idx * 95
        svg.append(f'<text x="{lx0}" y="{ry-8}" class="tick" font-weight="700">{row_lbl}</text>')
        cur_x = lx0
        for name, sz, col in segs:
            sw = (sz / total_b) * lw
            svg.append(f'<rect x="{cur_x:.1f}" y="{ry}" width="{sw:.1f}" height="38" fill="{col}" stroke="#ffffff" stroke-width="1" rx="2"/>')
            if sw > 46:
                svg.append(f'<text x="{cur_x+sw/2:.1f}" y="{ry+23}" text-anchor="middle" class="seg">{name}</text>')
            cur_x += sw

    # 64 KiB limit line
    lim_x = lx0 + lw
    svg.append(f'<line x1="{lim_x}" y1="{ly0-18}" x2="{lim_x}" y2="{ly0+155}" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{lx0}" y="{ly0+153}" class="subtitle">MoE also includes 384 B for pair and 16 B for tls + padding.</text>')
    svg.append(f'<text x="{lim_x-4}" y="{ly0+170}" text-anchor="end" class="val" fill="#b91c1c">64 KiB Limit (65,536 B)</text>')

    # Task count callout box
    svg.append(f'<rect x="{lx0}" y="276" width="{lw}" height="74" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+12}" y="298" class="tick" font-weight="700">TP4 shared expert scheduling · 576 / 16 = 36 tasks per tile</text>')
    svg.append(f'<text x="{lx0+12}" y="317" class="tick">M42 fits in 1 pass (252 ≤ 256). M43 needs 288 tasks.</text>')
    svg.append(f'<text x="{lx0+12}" y="336" class="tick">M96 fits in 2 passes (576 ≤ 608 tasks at 304 CTA).</text>')

    # --- Right panel: Standalone FFN M96 Ablation + E2E C96 ---
    rx0, ry0, rw, rh = 530, 72, 390, 175
    svg.append(f'<text x="{rx0}" y="30" class="title">M96 FFN Ablation (μs) &amp; TP4 C96 E2E Gain</text>')
    svg.append(f'<text x="{rx0}" y="47" class="subtitle">Synthetic M96 FFN · median of 10 four-rank graph timing windows</text>')

    ymax = 760
    for yv in (0, 200, 400, 600):
        yy = ry0 + rh - (yv / ymax) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    ffn_bars = [
        ("SERIAL288/M96", "FRESH96", "1 slot · 288 CTA", "#94a3b8"),
        ("SDL288/M96", "SDL288", "Int16 route + 2 slots", "#2563eb"),
        ("SDL304/M96", "SDL304", "grid only · 304 CTA", "#0d9488"),
    ]
    bw = 62
    step = rw / len(ffn_bars)
    for i, (record, label, detail, col) in enumerate(ffn_bars):
        v = metrics["FFN"][record]["median_us"]
        cx = rx0 + i * step + step / 2
        bh = (v / ymax) * rh
        by = ry0 + rh - bh
        svg.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" class="val">{v:.1f} μs</text>')
        if i > 0:
            previous_record = ffn_bars[i - 1][0]
            previous_us = metrics["FFN"][previous_record]["median_us"]
            note = f"{100 * (v / previous_us - 1):+.2f}%".replace("-", "−")
            svg.append(f'<text x="{cx:.1f}" y="{by+18:.1f}" text-anchor="middle" class="seg">{note}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="tick" font-weight="600">{label}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+29}" text-anchor="middle" class="subtitle">{detail}</text>')

    # Bottom E2E C96 callout
    service = {
        row["variant"]: row for row in metrics["service_arms"]
        if row["job_id"] == "3877" and row["concurrency"] == 96
    }
    svg.append(f'<rect x="{rx0}" y="294" width="{rw}" height="68" fill="#ecfdf5" stroke="#6ee7b7" rx="6"/>')
    svg.append(f'<text x="{rx0+12}" y="312" class="val" fill="#065f46">4×MI325X · TP4 C96 · 8K/1K · Stock ON → SDL304</text>')
    for metric, label, unit, y in [
        ("output_throughput", "Output throughput", "tok/s", 332),
        ("mean_tpot_ms", "Mean TPOT", "ms", 350),
    ]:
        stock, candidate = service["ON"][metric], service["SDL304"][metric]
        change = f"{100 * (candidate / stock - 1):+.2f}%".replace("-", "−")
        svg.append(f'<text x="{rx0+12}" y="{y}" class="tick">{label}  {stock:.2f} → {candidate:.2f} {unit} ({change})</text>')

    svg.append('</svg>')
    (HERE / "fig1_mono_m96_summary.svg").write_text("\n".join(svg))


def generate_threshold_and_k2_chart() -> None:
    import csv

    sweep = {}
    with (HERE / "mono_threshold_summary.csv").open() as f:
        for r in csv.DictReader(f):
            sweep[(r["variant"], int(r["concurrency"]))] = r

    stages = {}
    with (HERE / "mono_k2_stages.csv").open() as f:
        for r in csv.DictReader(f):
            stages[(int(r["M"]), r["stage"])] = r

    W, H = 1040, 410
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .gain { font-size: 9.5px; fill: #065f46; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: C42 / C48 / C80 / C96 Output Throughput (8K/512) ---
    lx0, ly0, lw, lh = 64, 70, 430, 232
    ymin, ymax = 800, 1320

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="{lx0}" y="28" class="title">4×MI325X TP4 Threshold Sweep · Output Throughput (8K/512)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Stock falls off the M42 cliff at C48 (1.3% mono hit); SDL304 sustains 100% hit</text>')

    for yv in (800, 900, 1000, 1100, 1200, 1300):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    cs = [42, 48, 80, 96]
    gw = lw / len(cs)
    bw = 34
    for gi, c in enumerate(cs):
        gx = lx0 + gi * gw + gw / 2
        sv = float(sweep[("stock", c)]["output_token_s"])
        kv = float(sweep[("sdl304", c)]["output_token_s"])
        stpot = float(sweep[("stock", c)]["median_tpot_ms"])
        ktpot = float(sweep[("sdl304", c)]["median_tpot_ms"])
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+33}" text-anchor="middle" class="subtitle">{stpot:.1f}→{ktpot:.1f} ms</text>')

        for ai, (v, col) in enumerate([(sv, "#64748b"), (kv, "#0d9488")]):
            bx = gx + (ai - 0.5) * (bw + 6) - bw / 2
            by = ly_of(v)
            bh = ly0 + lh - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
            if ai == 1:
                pct = (kv / sv - 1.0) * 100
                svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{pct:+.1f}%</text>')

    svg.append(f'<rect x="{lx0}" y="362" width="11" height="11" fill="#64748b" rx="2"/>')
    svg.append(f'<text x="{lx0+16}" y="371" class="tick">Stock mono (M≤42)</text>')
    svg.append(f'<rect x="{lx0+155}" y="362" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{lx0+171}" y="371" class="tick">SDL304 (M≤96, 100% hit)</text>')
    svg.append(f'<text x="{lx0+330}" y="371" class="subtitle">Labels under C: median TPOT</text>')

    # --- Right panel: K2 Internal Stage Median Durations (M64 vs M96) ---
    rx0, ry0, rw = 558, 70, 440
    svg.append(f'<text x="{rx0}" y="28" class="title">K2 Internal Stage Breakdown (CTA Median μs, Ratio=0)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">CTAs run concurrently (bars are non-additive); calibrated vs uninstrumented K2</text>')

    stage_defs = [
        ("attention_back", "Attention back", "#3b82f6"),
        ("ffn_seam", "FFN seam", "#f59e0b"),
        ("moe_inclusive", "MoE (inclusive)", "#dc2626"),
        ("attention_peer_poll", "Attn peer poll*", "#8b5cf6"),
        ("moe_peer_poll", "MoE peer poll*", "#ec4899"),
    ]
    bar_x = rx0 + 112
    max_bw = 250
    max_us = 540.0

    for si, (skey, slbl, col) in enumerate(stage_defs):
        cy = ry0 + 10 + si * 46
        svg.append(f'<text x="{bar_x-8}" y="{cy+19}" text-anchor="end" class="tick" font-weight="600">{slbl}</text>')
        for mi, (m, alpha, tag) in enumerate([(64, "0.55", "M64"), (96, "1.0", "M96")]):
            v = float(stages[(m, skey)]["median_us"])
            w = max((v / max_us) * max_bw, 3.0)
            by = cy + mi * 17
            svg.append(f'<rect x="{bar_x}" y="{by}" width="{w:.1f}" height="14" fill="{col}" fill-opacity="{alpha}" rx="2"/>')
            svg.append(f'<text x="{bar_x+w+6:.1f}" y="{by+11}" class="val">{tag}: {v:.1f} μs</text>')

    # Calibration callout box
    m64_f = float(stages[(64, "cta_total")]["formal_k2_us"])
    m64_i = float(stages[(64, "cta_total")]["instrumented_k2_us"])
    m64_o = float(stages[(64, "cta_total")]["overhead_pct"])
    m96_f = float(stages[(96, "cta_total")]["formal_k2_us"])
    m96_i = float(stages[(96, "cta_total")]["instrumented_k2_us"])
    m96_o = float(stages[(96, "cta_total")]["overhead_pct"])

    svg.append(f'<rect x="{rx0}" y="308" width="{rw+18}" height="74" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{rx0+10}" y="328" class="val">Formal vs Instrumented K2 Calibration (4-rank max median):</text>')
    svg.append(f'<text x="{rx0+10}" y="348" class="subtitle">• M64 (256 CTA): formal {m64_f:.1f} vs inst {m64_i:.1f} μs ({m64_o:+.2f}%, within noise)</text>')
    svg.append(f'<text x="{rx0+10}" y="368" class="subtitle">• M96 (304 CTA): formal {m96_f:.1f} vs inst {m96_i:.1f} μs ({m96_o:+.2f}%) · *poll subset</text>')

    svg.append("</svg>")
    (HERE / "fig2_mono_threshold_and_k2.svg").write_text("\n".join(svg))


def generate_dedup_and_decode_only_chart() -> None:
    import csv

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

    W, H = 1060, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .gain { font-size: 9.5px; fill: #065f46; font-weight: 700; }",
        "  .seg { font-size: 9.5px; fill: #ffffff; font-weight: 600; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: TP0 Memory Breakdown (A / B / C) + 320K Pressure Callout ---
    lx0, ly0, lw = 48, 76, 445
    svg.append(f'<text x="{lx0}" y="28" class="title">Decode-Only Weight Deduplication: VRAM &amp; KV Budget (TP4)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Same 0.32 image (GiB/GPU, TP0); C frees 93.23 GiB/GPU and beats No-Mono by +22.8 GiB KV</text>')

    max_gib = 232.0
    bar_x = lx0 + 110
    bar_w = lw - 118
    arm_defs = [
        ("A", "A · No Mono", "#64748b"),
        ("B", "B · SDL304 Kept", "#dc2626"),
        ("C", "C · SDL304 Dedup", "#0d9488"),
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
        svg.append(f'<text x="{bar_x}" y="{cy+46}" class="subtitle">KV capacity: {toks_m:.2f}M tokens' + (" (+172.9% vs B, +18.6% vs A)" if arm == "C" else "") + "</text>")

    # Legend left
    svg.append(f'<rect x="{lx0}" y="274" width="11" height="11" fill="#475569" rx="2"/>')
    svg.append(f'<text x="{lx0+16}" y="283" class="tick">Weights + Non-Torch</text>')
    svg.append(f'<rect x="{lx0+160}" y="274" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{lx0+176}" y="283" class="tick">Available KV Budget (Dedup C)</text>')

    # 320K Pressure Callout box (now 3-way: A / B_stock / C)
    pa, pb, pd = press["A"], press["B_stock"], press["C"]
    p_tps_vs_a = (float(pd["d_generation_window_tokens_s"]) / float(pa["d_generation_window_tokens_s"]) - 1.0) * 100
    p_tps_vs_b = (float(pd["d_generation_window_tokens_s"]) / float(pb["d_generation_window_tokens_s"]) - 1.0) * 100
    p_tpot_vs_a = (float(pd["d_mean_tpot_ms"]) / float(pa["d_mean_tpot_ms"]) - 1.0) * 100
    p_tpot_vs_b = (float(pd["d_mean_tpot_ms"]) / float(pb["d_mean_tpot_ms"]) - 1.0) * 100
    svg.append(f'<rect x="{lx0}" y="302" width="{lw}" height="98" fill="#ecfdf5" stroke="#6ee7b7" rx="6"/>')
    svg.append(f'<text x="{lx0+12}" y="321" class="val" fill="#065f46">1P1D (TP4+TP4) Real PD 3-Way Pressure (320 Ki/8 Ki, C96, 96/96):</text>')
    svg.append(f'<text x="{lx0+12}" y="340" class="tick">• Peak KV: A {float(pa["d_kv_peak_percent"]):.1f}% (0) · Stock B {float(pb["d_kv_peak_percent"]):.2f}% (1 preempt) → C {float(pd["d_kv_peak_percent"]):.1f}% (0)</text>')
    svg.append(f'<text x="{lx0+12}" y="359" class="tick">• D tok/s: A {float(pa["d_generation_window_tokens_s"]):.0f} · B {float(pb["d_generation_window_tokens_s"]):.0f} → C {float(pd["d_generation_window_tokens_s"]):.0f} ({p_tps_vs_a:+.1f}% vs A, {p_tps_vs_b:+.1f}% vs B)</text>')
    svg.append(f'<text x="{lx0+12}" y="378" class="tick">• D TPOT: A {float(pa["d_mean_tpot_ms"]):.1f} · B {float(pb["d_mean_tpot_ms"]):.1f} → C {float(pd["d_mean_tpot_ms"]):.1f} ms ({p_tpot_vs_a:+.1f}% vs A, {p_tpot_vs_b:+.1f}% vs B)</text>')
    svg.append(f'<text x="{lx0+12}" y="393" class="subtitle">100% remote KV hit across all 3 arms; C hits 1,286 M96 304-CTA steps</text>')

    # --- Right panel: DecodeBenchConnector Pure Decode-Only Throughput (NUMA 0 B vs C, NUMA 1 A vs C) ---
    rx0, ry0, rw, rh = 562, 76, 464, 240
    ymin, ymax = 1100.0, 2750.0

    def ry_of(v: float) -> float:
        return ry0 + (ymax - v) / (ymax - ymin) * rh

    svg.append(f'<text x="{rx0}" y="28" class="title">Pure Decode-Only Throughput (DecodeBenchConnector, 8K/512)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">Same-NUMA crossover (48 rounds, 12,768 reqs, 0 failures); C80/C96 hit 100% 304-CTA</text>')

    for yv in (1200, 1500, 1800, 2100, 2400, 2700):
        yy = ry_of(yv)
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    cs = [42, 48, 80, 96]
    gw = rw / len(cs)
    bw = 26
    for gi, c in enumerate(cs):
        gx = rx0 + gi * gw + gw / 2
        r_cb = comp[("same_numa0_C_vs_B", c)]
        r_ca = comp[("same_numa1_C_vs_A", c)]
        va = float(r_ca["reference_server_decode_step_window_output_tokens_s"])
        vb = float(r_cb["reference_server_decode_step_window_output_tokens_s"])
        vc = float(r_cb["candidate_server_decode_step_window_output_tokens_s"])
        pct_cb = float(r_cb["server_decode_step_window_output_tokens_s_change_pct"])
        pct_ca = float(r_ca["server_decode_step_window_output_tokens_s_change_pct"])

        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+18}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+32}" text-anchor="middle" class="subtitle">vsA {pct_ca:+.1f}%</text>')

        bars = [(va, "#94a3b8", None), (vb, "#475569", None), (vc, "#0d9488", pct_cb)]
        for ai, (v, col, gain) in enumerate(bars):
            bx = gx + (ai - 1) * (bw + 4) - bw / 2
            by = ry_of(v)
            bh = ry0 + rh - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="2.5"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
            if gain is not None:
                svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{gain:+.1f}%</text>')

    # Legend right
    svg.append(f'<rect x="{rx0}" y="372" width="11" height="11" fill="#94a3b8" rx="2"/>')
    svg.append(f'<text x="{rx0+15}" y="381" class="tick">A · No Mono (NUMA1)</text>')
    svg.append(f'<rect x="{rx0+150}" y="372" width="11" height="11" fill="#475569" rx="2"/>')
    svg.append(f'<text x="{rx0+165}" y="381" class="tick">B · Stock M42 (NUMA0)</text>')
    svg.append(f'<rect x="{rx0+312}" y="372" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{rx0+327}" y="381" class="tick">C · SDL304 Dedup</text>')
    svg.append(f'<text x="{rx0}" y="398" class="subtitle">Top green = same-NUMA0 gain vs Stock B; bottom = same-NUMA1 gain vs No-Mono A</text>')

    svg.append("</svg>")
    (HERE / "fig3_mono_dedup_and_decode_only.svg").write_text("\n".join(svg))


def generate_longctx_and_k2_optim_chart() -> None:
    # Load 8K + long-context DecodeBench NUMA 1 (A vs C) and NUMA 0 (B_sdl304 vs C)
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

    ablation = {}
    with (HERE / "mono_k2_ablation.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["m"]) == 96 and r["status"] == "measured":
                ablation[r["candidate"]] = r

    W, H = 1090, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .note { font-size: 9.8px; fill: #374151; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .gain { font-size: 9.5px; fill: #065f46; font-weight: 700; }",
        "  .loss { font-size: 9.5px; fill: #b91c1c; font-weight: 700; }",
        "  .inbar { font-size: 9.5px; fill: #ffffff; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: C96 Pure Decode Context-Length Scaling (8K -> 544K, NUMA 1 A vs C) ---
    lx0, ly0, lw, lh = 64, 72, 440, 235
    ymax = 2800.0
    ymin = 800.0

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="{lx0}" y="28" class="title">C96 Pure Decode Context Scaling (8K → 544K, Same NUMA 1)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">C (SDL304 Dedup) gain vs No-Mono A widens +20.6% → +26.8%; vs B_sdl304 ≈0.00%</text>')

    for yv in (800, 1200, 1600, 2000, 2400, 2800):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    pts_meta = [
        ("8K", float(c96_8k["reference_server_decode_step_window_output_tokens_s"]), float(c96_8k["candidate_server_decode_step_window_output_tokens_s"]), float(c96_8k["server_decode_step_window_output_tokens_s_change_pct"])),
        ("32K", float(long_ca[32768]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[32768]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[32768]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("64K", float(long_ca[65536]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[65536]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[65536]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("128K", float(long_ca[131072]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[131072]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[131072]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("256K", float(long_ca[262144]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[262144]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[262144]["server_decode_step_window_output_tokens_s_change_pct"])),
        ("544K", float(long_ca[557056]["reference_server_decode_step_window_output_tokens_s"]), float(long_ca[557056]["candidate_server_decode_step_window_output_tokens_s"]), float(long_ca[557056]["server_decode_step_window_output_tokens_s_change_pct"])),
    ]
    xs = [lx0 + 26 + i * ((lw - 52) / (len(pts_meta) - 1)) for i in range(len(pts_meta))]
    poly_a = " ".join(f"{xs[i]:.1f},{ly_of(p[1]):.1f}" for i, p in enumerate(pts_meta))
    poly_c = " ".join(f"{xs[i]:.1f},{ly_of(p[2]):.1f}" for i, p in enumerate(pts_meta))
    svg.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2.4" points="{poly_a}"/>')
    svg.append(f'<polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{poly_c}"/>')

    for i, (lbl, va, vc, pct) in enumerate(pts_meta):
        px = xs[i]
        ya, yc = ly_of(va), ly_of(vc)
        svg.append(f'<circle cx="{px:.1f}" cy="{ya:.1f}" r="4.2" fill="#64748b" stroke="#ffffff" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{px:.1f}" cy="{yc:.1f}" r="4.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.2"/>')
        svg.append(f'<text x="{px:.1f}" y="{yc-9:.1f}" text-anchor="middle" class="gain">{pct:+.1f}%</text>')
        svg.append(f'<text x="{px:.1f}" y="{ya+15:.1f}" text-anchor="middle" class="subtitle">{va:.0f}</text>')
        svg.append(f'<text x="{px:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick" font-weight="600">{lbl}</text>')

    # Legend & callout left
    svg.append(f'<line x1="{lx0}" y1="342" x2="{lx0+20}" y2="342" stroke="#0d9488" stroke-width="2.6"/>')
    svg.append(f'<text x="{lx0+26}" y="346" class="tick">C · SDL304 Dedup (NUMA 1, 100% 304-CTA)</text>')
    svg.append(f'<line x1="{lx0+268}" y1="342" x2="{lx0+288}" y2="342" stroke="#64748b" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx0+294}" y="346" class="tick">A · No Mono (NUMA 1)</text>')
    svg.append(f'<rect x="{lx0}" y="358" width="{lw}" height="44" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+10}" y="376" class="val">NUMA 0 Weight-Dedup Isolation (C vs B_sdl304, 32K–256K):</text>')
    svg.append(f'<text x="{lx0+10}" y="393" class="note">Throughput −0.01% to +0.02% (zero overhead); 256K KV peak 81.3% → 29.8%</text>')

    # --- Right panel: Mono K2 M96 Multi-Lever Kernel Optimization Ablation ---
    rx0, ry0, rw, rh = 556, 72, 510, 235
    svg.append(f'<text x="{rx0}" y="28" class="title">Mono K2 M96 Kernel Optimization Ablation (Same-NUMA FFN)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">All measured candidates meet LDS ≤ 65,536 B &amp; 0 VGPR spill; A1+B bitwise identical</text>')

    items = [
        ("A1 Bit-Repack + Down-Late", float(ablation["a1-pack-b-down-late"]["speedup_pct"]), "594.6 μs · VALU/MFMA −7.5%"),
        ("A1 Bit-Repack Only", float(ablation["a1-pack"]["speedup_pct"]), "600.3 μs · bitwise"),
        ("B Down-Late Only", float(ablation["b-down-late"]["speedup_pct"]), "626.9 μs · BW +8.5%"),
        ("C Tile Reassign (After Shared)", float(ablation["c-down-after-shared"]["speedup_pct"]), "643.0 μs"),
        ("A1 SWAR v_perm", float(ablation["a1-perm"]["speedup_pct"]), "626.1 μs · VALU +4.0%"),
        ("C Tile Reassign (After Main)", float(ablation["c-down-after-first"]["speedup_pct"]), "684.8 μs"),
        ("A1 E8M0 Fold", float(ablation["a1-fold"]["speedup_pct"]), "VALU −49% but read +81.8%"),
    ]
    xmin, xmax = -19.0, 8.0
    bar_x0 = rx0 + 178
    bar_w = rw - 190

    def rx_of(v: float) -> float:
        return bar_x0 + (v - xmin) / (xmax - xmin) * bar_w

    zx = rx_of(0.0)
    for xv in (-15, -10, -5, 0, 5):
        xx = rx_of(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{ry0}" x2="{xx:.1f}" y2="{ry0+rh}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick">{xv:+d}%</text>')
    svg.append(f'<line x1="{zx:.1f}" y1="{ry0}" x2="{zx:.1f}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{bar_x0}" y1="{ry0+rh}" x2="{bar_x0+bar_w}" y2="{ry0+rh}" class="axis"/>')

    row_h = rh / len(items)
    for idx, (name, sp, note) in enumerate(items):
        cy = ry0 + idx * row_h + row_h / 2
        bh = 19
        svg.append(f'<text x="{bar_x0-10}" y="{cy+3.5:.1f}" text-anchor="end" class="tick" font-weight="600">{name}</text>')
        if sp >= 0:
            x1 = zx
            w = rx_of(sp) - zx
            col = "#0d9488" if sp >= 3.0 else "#2563eb"
            svg.append(f'<rect x="{x1:.1f}" y="{cy-bh/2:.1f}" width="{max(w, 2.0):.1f}" height="{bh}" fill="{col}" rx="2.5"/>')
            svg.append(f'<text x="{x1+w+5:.1f}" y="{cy+3.5:.1f}" class="gain">{sp:+.2f}%</text>')
        else:
            x1 = rx_of(sp)
            w = zx - x1
            col = "#dc2626" if sp <= -10.0 else "#f59e0b"
            svg.append(f'<rect x="{x1:.1f}" y="{cy-bh/2:.1f}" width="{max(w, 2.0):.1f}" height="{bh}" fill="{col}" rx="2.5"/>')
            if w >= 52:
                svg.append(f'<text x="{x1+w/2:.1f}" y="{cy+3.5:.1f}" text-anchor="middle" class="inbar">{sp:+.2f}%</text>')
            else:
                svg.append(f'<text x="{x1-5:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="loss">{sp:+.2f}%</text>')

    svg.append(f'<rect x="{rx0}" y="340" width="{rw}" height="62" fill="#fff7ed" stroke="#fed7aa" rx="6"/>')
    svg.append(f'<text x="{rx0+12}" y="358" class="val" fill="#9a3412">Hardware Attribution Summary (M96 K2, 304 CTA):</text>')
    svg.append(f'<text x="{rx0+12}" y="376" class="note">• All 335 SGPR spills lie outside hot K32 loops; Routed Down tail +40.5% (194 vs 138 μs)</text>')
    svg.append(f'<text x="{rx0+12}" y="393" class="note">• A2 chained-MFMA rejected by fixed-prefill KL gate (0.283 / 0.035 &gt; 0.001 nat)</text>')

    svg.append("</svg>")
    (HERE / "fig4_mono_longctx_and_k2_optim.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    generate_mono_chart()
    generate_threshold_and_k2_chart()
    generate_dedup_and_decode_only_chart()
    generate_longctx_and_k2_optim_chart()
    print("Generated Mono M96 SVGs.")
