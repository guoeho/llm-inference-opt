#!/usr/bin/env python3
"""Generate publication-style SVG charts from verified CSV data (stdlib only)."""
import csv
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent


def generate_mi325x_chart() -> None:
    # Load E2E CSV (throughput + mean TPOT across C16/32/64)
    e2e_tps = {}
    e2e_tpot = {}
    with open(HERE / "mi325x_e2e_three_arm.csv") as f:
        for r in csv.DictReader(f):
            key = (r["arm"], int(r["C"]))
            e2e_tps[key] = float(r["output_tok_s"])
            e2e_tpot[key] = float(r["TPOT_ms"])

    W, H = 1040, 390
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        '  .title { font-size: 14px; font-weight: 700; }',
        '  .subtitle { font-size: 11px; fill: #6b7280; }',
        '  .axis { stroke: #9ca3af; stroke-width: 1; }',
        '  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }',
        '  .tick { font-size: 11px; fill: #4b5563; }',
        '  .val { font-size: 10.5px; font-weight: 600; }',
        '  .gain { font-size: 9.5px; fill: #065f46; font-weight: 700; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    colors = {"baseline": "#64748b", "candidate": "#2563eb", "int4": "#d97706"}
    labels = {"baseline": "MXFP4-W4A16", "candidate": "MXFP4-W4A8", "int4": "INT4-W4A8 (CK)"}
    arms = ["baseline", "candidate", "int4"]
    cs = [16, 32, 64]

    # --- Left panel: MI325X E2E Output Throughput ---
    lx0, ly0, lw, lh = 64, 70, 415, 240
    ymax = 1180
    svg.append(f'<text x="{lx0}" y="28" class="title">MI325X TP2/EP2 Output Throughput (8K/1K)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Same GPU/CPU/NUMA vs MXFP4-W4A16 (tuned) baseline (tok/s, higher is better)</text>')

    for yv in (0, 250, 500, 750, 1000):
        yy = ly0 + lh - (yv / ymax) * lh
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    group_w = lw / len(cs)
    bar_w = 32
    for gi, c in enumerate(cs):
        gx = lx0 + gi * group_w + group_w / 2
        base_v = e2e_tps[("baseline", c)]
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+20}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        for ai, arm in enumerate(arms):
            v = e2e_tps[(arm, c)]
            bx = gx + (ai - 1) * (bar_w + 5) - bar_w / 2
            bh = (v / ymax) * lh
            by = ly0 + lh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{colors[arm]}" rx="3"/>')
            svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
            if arm != "baseline":
                pct = (v - base_v) / base_v * 100
                svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">+{pct:.1f}%</text>')

    # --- Right panel: MI325X E2E Mean TPOT ---
    rx0, ry0, rw, rh = 564, 70, 415, 240
    ymax_t = 96
    svg.append(f'<text x="{rx0}" y="28" class="title">MI325X TP2/EP2 Mean TPOT (8K/1K)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">Same 27 formal rounds, 4,032 reqs, 0 fail (ms/tok, lower is better)</text>')

    for yv in (0, 20, 40, 60, 80):
        yy = ry0 + rh - (yv / ymax_t) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    for gi, c in enumerate(cs):
        gx = rx0 + gi * group_w + group_w / 2
        base_v = e2e_tpot[("baseline", c)]
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+20}" text-anchor="middle" class="tick" font-weight="700">C{c}</text>')
        for ai, arm in enumerate(arms):
            v = e2e_tpot[(arm, c)]
            bx = gx + (ai - 1) * (bar_w + 5) - bar_w / 2
            bh = (v / ymax_t) * rh
            by = ry0 + rh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{colors[arm]}" rx="3"/>')
            svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
            if arm != "baseline":
                pct = (v - base_v) / base_v * 100
                svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-17:.1f}" text-anchor="middle" class="gain">{pct:+.1f}%</text>')

    # Shared centered legend at bottom
    leg_start = 290
    for i, arm in enumerate(arms):
        lx = leg_start + i * 165
        ly = 360
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" fill="{colors[arm]}" rx="2"/>')
        svg.append(f'<text x="{lx+16}" y="{ly}" class="tick">{labels[arm]}</text>')

    svg.append('</svg>')
    (HERE / "fig1_mi325x_e2e_throughput_tpot.svg").write_text("\n".join(svg))


def generate_h200_chart() -> None:
    samples = {}
    with (HERE / "h200_e2e_rounds.csv").open() as f:
        for row in csv.DictReader(f):
            if row["validation"] != "passed" or int(row["failed_requests"]) != 0:
                raise ValueError(f'Invalid H200 measurement in {row["run"]} round {row["round"]}')
            key = (int(row["max_concurrency"]), int(row["numa"]), row["backend"])
            rounds = samples.setdefault(key, {})
            round_id = int(row["round"])
            if round_id in rounds:
                raise ValueError(f'Duplicate H200 round {round_id} for {key}')
            rounds[round_id] = float(row["output_throughput"])
    means = {}
    for key, rounds in samples.items():
        if rounds.keys() != {1, 2, 3}:
            raise ValueError(f'Expected three formal rounds for {key}')
        means[key] = fmean(rounds.values())

    data = []
    for concurrency in (16, 32, 64):
        gains = []
        humming_group = 0 if concurrency == 16 else 1
        for backend, group in (("CUTLASS", 0), ("Humming", humming_group)):
            reference = means[concurrency, group, "Marlin"]
            gains.append(100 * (means[concurrency, group, backend] / reference - 1))
        data.append((f"C{concurrency}", *gains))
    # Load 1xH200 single-layer EP4 6-point CUDA Graph timing & NCU summary
    ep4_sp = {}
    with (HERE / "h200_ep4_three_way_timing.csv").open() as f:
        for r in csv.DictReader(f):
            ep4_sp[(int(r["M"]), r["arm"])] = float(r["speedup_vs_marlin"])

    ncu_sum = {}
    with (HERE / "h200_ep4_three_way_ncu.csv").open() as f:
        for r in csv.DictReader(f):
            if r["row_type"] == "summary":
                ncu_sum[(int(r["M"]), r["arm"])] = r

    W, H = 1080, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .subtitle { font-size: 10px; fill: #6b7280; }',
        '  .axis { stroke: #6b7280; stroke-width: 1.2; }',
        '  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }',
        '  .ref { stroke: #94a3b8; stroke-width: 1.2; stroke-dasharray: 5,4; }',
        '  .tick { font-size: 10.5px; fill: #4b5563; }',
        '  .note { font-size: 9.6px; fill: #374151; }',
        '  .val { font-size: 10px; font-weight: 600; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: 4xH200 TP4/EP4 E2E Throughput Gain over same-group Marlin ---
    lx0, ly0, lw, lh = 62, 74, 445, 225
    ymin, ymax = -6, 30

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="{lx0}" y="28" class="title">4×H200 TP4/EP4 E2E Gain vs Same-Group Marlin (8K/1K)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Mean of 3 rounds · C16 same-GPU 3-way (GPU 0–3); C32/C64 paired on GPU 0–3 / 4–7</text>')

    for yv in (-5, 0, 5, 10, 15, 20, 25, 30):
        yy = ly_of(yv)
        cls = "axis" if yv == 0 else "grid"
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="{cls}"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}%</text>')

    y_zero = ly_of(0)
    gw = lw / len(data)
    bw = 42
    for i, (lbl, cut, hum) in enumerate(data):
        cx = lx0 + i * gw + gw / 2
        svg.append(f'<text x="{cx:.1f}" y="{ly0+lh+20}" text-anchor="middle" class="tick" font-weight="600">{lbl}</text>')
        for j, (v, col) in enumerate([(cut, "#d97706"), (hum, "#16a34a")]):
            bx = cx + (j - 0.5) * (bw + 10) - bw / 2
            yv = ly_of(v)
            by = min(yv, y_zero)
            bh = abs(yv - y_zero)
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            ty = by - 6 if v >= 0 else by + bh + 12
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{ty:.1f}" text-anchor="middle" class="val">{v:+.2f}%</text>')

    svg.append(f'<rect x="{lx0}" y="338" width="11" height="11" fill="#d97706" rx="2"/>')
    svg.append(f'<text x="{lx0+16}" y="347" class="tick">INT4-W4A8 (CUTLASS)</text>')
    svg.append(f'<rect x="{lx0+210}" y="338" width="11" height="11" fill="#16a34a" rx="2"/>')
    svg.append(f'<text x="{lx0+226}" y="347" class="tick">MXFP4-W4A8 (Humming)</text>')
    svg.append(f'<rect x="{lx0}" y="362" width="{lw}" height="42" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+10}" y="379" class="val">C16 Same-GPU Detail (GPUs 0–3):</text>')
    svg.append(f'<text x="{lx0+10}" y="395" class="note">p90 TPOT: Marlin 17.82 → CUTLASS 18.47 (+3.6%) | Humming 15.54 ms (−12.8%)</text>')

    # --- Right panel: 1xH200 Single-Layer EP4 6-Point Graph Speedup + NCU Callout ---
    rx0, ry0, rw, rh = 564, 74, 492, 212
    rymin, rymax = 0.5, 2.85

    def ry_of(v: float) -> float:
        return ry0 + (rymax - v) / (rymax - rymin) * rh

    svg.append(f'<text x="{rx0}" y="28" class="title">1×H200 Single-Layer EP4 Speedup vs Marlin (96 Experts)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">CUDA Graph median (21 rounds, GPU 0, natural boost 1980→1890–1965 MHz)</text>')

    for yv in (0.5, 1.0, 1.5, 2.0, 2.5):
        yy = ry_of(yv)
        cls = "ref" if yv == 1.0 else "grid"
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="{cls}"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.1f}×</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    ms = [16, 64, 192, 1024, 4096, 8192]
    xs = [rx0 + 26 + i * ((rw - 52) / (len(ms) - 1)) for i in range(len(ms))]
    pts_cut = " ".join(f"{xs[i]:.1f},{ry_of(ep4_sp[(m, 'cutlass')]):.1f}" for i, m in enumerate(ms))
    pts_hum = " ".join(f"{xs[i]:.1f},{ry_of(ep4_sp[(m, 'humming')]):.1f}" for i, m in enumerate(ms))
    svg.append(f'<polyline fill="none" stroke="#d97706" stroke-width="2.4" points="{pts_cut}"/>')
    svg.append(f'<polyline fill="none" stroke="#16a34a" stroke-width="2.6" points="{pts_hum}"/>')

    for i, m in enumerate(ms):
        px = xs[i]
        vc = ep4_sp[(m, "cutlass")]
        vh = ep4_sp[(m, "humming")]
        yc, yh = ry_of(vc), ry_of(vh)
        svg.append(f'<circle cx="{px:.1f}" cy="{yc:.1f}" r="4.2" fill="#d97706" stroke="#ffffff" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{px:.1f}" cy="{yh:.1f}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="1.2"/>')
        svg.append(f'<text x="{px:.1f}" y="{yh-8:.1f}" text-anchor="middle" class="val" fill="#15803d">{vh:.2f}×</text>')
        svg.append(f'<text x="{px:.1f}" y="{yc+15:.1f}" text-anchor="middle" class="val" fill="#b45309">{vc:.2f}×</text>')
        svg.append(f'<text x="{px:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick" font-weight="600">M={m}</text>')

    m16_m, m16_c, m16_h = ncu_sum[(16, "marlin")], ncu_sum[(16, "cutlass")], ncu_sum[(16, "humming")]
    m8_m, m8_c, m8_h = ncu_sum[(8192, "marlin")], ncu_sum[(8192, "cutlass")], ncu_sum[(8192, "humming")]
    svg.append(f'<rect x="{rx0}" y="318" width="{rw}" height="86" fill="#f0fdf4" stroke="#86efac" rx="6"/>')
    svg.append(f'<text x="{rx0+10}" y="335" class="val" fill="#166534">Nsight Compute Breakdown (single-call ncu, separate from Graph replay):</text>')
    svg.append(f'<text x="{rx0+10}" y="352" class="note">• M=16 HBM BW: Marlin {float(m16_m["dram_peak_pct"]):.1f}% · CUTLASS {float(m16_c["dram_peak_pct"]):.1f}% · Humming {float(m16_h["dram_peak_pct"]):.1f}% (W13 77.3%)</text>')
    svg.append(f'<text x="{rx0+10}" y="369" class="note">• M=8192 GEMM (W13+W2): CUTLASS 1,231 μs vs Humming 1,242 μs (near parity)</text>')
    svg.append(f'<text x="{rx0+10}" y="386" class="note">• M=8192 Non-GEMM: CUTLASS 800 μs (act+quant 580 μs) vs Humming 363 μs (AI 234 vs 316)</text>')

    svg.append('</svg>')
    (HERE / "fig2_h200_cross_platform.svg").write_text("\n".join(svg))


def generate_roofline_pmc_chart() -> None:
    timing = {}
    with (HERE / "mi325x_roofline_timing_6m.csv").open() as f:
        for r in csv.DictReader(f):
            timing[(int(r["M"]), r["arm"])] = float(r["speedup_vs_strong_a16"])

    pmc = {}
    with (HERE / "mi325x_roofline_pmc.csv").open() as f:
        for r in csv.DictReader(f):
            pmc[(int(r["M"]), r["arm"])] = r

    W, H = 1060, 405
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .sec { font-size: 11px; font-weight: 700; fill: #334155; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .ref { stroke: #94a3b8; stroke-width: 1.2; stroke-dasharray: 5,4; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .note { font-size: 10px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: 6-point Single-Layer E384 Speedup ---
    lx0, ly0, lw, lh = 58, 70, 434, 240
    ms = [16, 64, 256, 1024, 4096, 8192]
    ymin, ymax = 0.6, 2.05

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="{lx0}" y="28" class="title">Single-Layer E384 Speedup vs MXFP4-W4A16 (1×MI325X)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Real Layer-0 weights (384 experts), HIP Graph replay across M = 16–8192</text>')

    for yv in (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0):
        yy = ly_of(yv)
        cls = "ref" if abs(yv - 1.0) < 1e-6 else "grid"
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="{cls}"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.1f}×</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    xs = [lx0 + 28 + i * ((lw - 56) / (len(ms) - 1)) for i in range(len(ms))]
    for x, m in zip(xs, ms):
        svg.append(f'<text x="{x:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick" font-weight="600">M{m}</text>')

    # Regime hint labels cleanly below x-axis ticks
    svg.append(f'<text x="{xs[0]-12:.1f}" y="{ly0+lh+34}" class="subtitle" style="font-size:9.5px">← Memory-bound</text>')
    svg.append(f'<text x="{xs[-1]+12:.1f}" y="{ly0+lh+34}" text-anchor="end" class="subtitle" style="font-size:9.5px">Compute-bound →</text>')

    for arm, col, dy_map in [
        ("mxfp4_fp8", "#2563eb", {16: -10, 64: -10, 256: -10, 1024: -10, 4096: 16, 8192: 16}),
        ("int4_a8w4", "#d97706", {16: 16, 64: 16, 256: 16, 1024: 16, 4096: -10, 8192: -10}),
    ]:
        pts = [(x, ly_of(timing[(m, arm)])) for x, m in zip(xs, ms)]
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        svg.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        for (px, py), m in zip(pts, ms):
            v = timing[(m, arm)]
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
            svg.append(f'<text x="{px:.1f}" y="{py+dy_map[m]:.1f}" text-anchor="middle" class="val" fill="{col}">{v:.2f}×</text>')

    # Callout for E384 CK dip
    mid_dip_x = (xs[1] + xs[2]) / 2
    svg.append(f'<text x="{mid_dip_x:.1f}" y="{ly_of(0.86)+30:.1f}" text-anchor="middle" class="note" style="font-size:9.5px;fill:#b45309">CK default tile dip (E384 only)</text>')

    # Left legend
    leg_y = 368
    svg.append(f'<line x1="{lx0}" y1="{leg_y}" x2="{lx0+18}" y2="{leg_y}" stroke="#2563eb" stroke-width="2.6"/>')
    svg.append(f'<text x="{lx0+24}" y="{leg_y+4}" class="tick">MXFP4-W4A8</text>')
    svg.append(f'<line x1="{lx0+142}" y1="{leg_y}" x2="{lx0+160}" y2="{leg_y}" stroke="#d97706" stroke-width="2.6"/>')
    svg.append(f'<text x="{lx0+166}" y="{leg_y+4}" class="tick">INT4-W4A8 (CK)</text>')
    svg.append(f'<line x1="{lx0+292}" y1="{leg_y}" x2="{lx0+310}" y2="{leg_y}" class="ref"/>')
    svg.append(f'<text x="{lx0+316}" y="{leg_y+4}" class="tick">MXFP4-W4A16 (1.0×)</text>')

    # --- Right panel: rocprofv3 Hardware Counters (M=16 BW & M=8192 TFLOPS) ---
    rx0 = 548
    bar_x = 650
    max_bw = 195
    arm_meta = [
        ("a16w4", "MXFP4-W4A16", "#64748b"),
        ("mxfp4_fp8", "MXFP4-W4A8", "#2563eb"),
        ("int4_a8w4", "INT4-W4A8", "#d97706"),
    ]

    svg.append(f'<text x="{rx0}" y="28" class="title">rocprofv3 Hardware Counters (M=16 &amp; M=8192)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">Same GPU, 4-pass PMC · Peak ref: 6.0 TB/s HBM, 1,307 / 2,615 TFLOPS (BF16 / FP8)</text>')

    # Top sub-panel: M=16 Effective HBM Bandwidth
    y_top = 78
    svg.append(f'<text x="{rx0}" y="{y_top}" class="sec">M = 16 (Memory-Bound): Effective HBM Bandwidth &amp; Total VALU</text>')
    bw_max_ref = 4.2
    for idx, (akey, albl, col) in enumerate(arm_meta):
        row = pmc[(16, akey)]
        bw_tbs = float(row["eff_hbm_bw_gbs"]) / 1000.0
        pct = float(row["hbm_peak_util_pct"])
        valu_m = float(row["sq_insts_valu"]) / 1e6
        ry = y_top + 14 + idx * 30
        bw_px = (bw_tbs / bw_max_ref) * max_bw
        svg.append(f'<text x="{bar_x-8}" y="{ry+14}" text-anchor="end" class="tick">{albl}</text>')
        svg.append(f'<rect x="{bar_x}" y="{ry}" width="{bw_px:.1f}" height="19" fill="{col}" rx="3"/>')
        svg.append(
            f'<text x="{bar_x+bw_px+7:.1f}" y="{ry+13.5}" class="val">{bw_tbs:.2f} TB/s ({pct:.1f}%) · {valu_m:.0f}M VALU</text>'
        )

    # Divider
    svg.append(f'<line x1="{rx0}" y1="194" x2="{W-24}" y2="194" class="grid"/>')

    # Bottom sub-panel: M=8192 Effective MFMA Compute
    y_bot = 216
    svg.append(f'<text x="{rx0}" y="{y_bot}" class="sec">M = 8192 (Compute-Bound): Effective TFLOPS &amp; VALU / MFMA</text>')
    tf_max_ref = 1050.0
    for idx, (akey, albl, col) in enumerate(arm_meta):
        row = pmc[(8192, akey)]
        tf = float(row["eff_tflops"])
        vm = float(row["valu_to_mfma_ratio"])
        ry = y_bot + 14 + idx * 30
        tf_px = (tf / tf_max_ref) * max_bw
        svg.append(f'<text x="{bar_x-8}" y="{ry+14}" text-anchor="end" class="tick">{albl}</text>')
        svg.append(f'<rect x="{bar_x}" y="{ry}" width="{tf_px:.1f}" height="19" fill="{col}" rx="3"/>')
        svg.append(
            f'<text x="{bar_x+tf_px+7:.1f}" y="{ry+13.5}" class="val">{tf:.0f} TFLOPS · VALU/MFMA {vm:.2f}</text>'
        )

    # Bottom note card on right
    svg.append(f'<rect x="{rx0}" y="346" width="{W-rx0-24}" height="40" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{rx0+10}" y="363" class="note">• M=16: W4A16 uses 253M VALU (1.8×–2.3× vs W4A8), capping BW at 44.2%.</text>')
    svg.append(f'<text x="{rx0+10}" y="379" class="note">• M=8192: identical 5,200.3 GFLOPs MFMA; SWAR adds +21% VALU/MFMA vs CK.</text>')

    svg.append("</svg>")
    (HERE / "fig3a_mi325x_roofline_pmc.svg").write_text("\n".join(svg))


def generate_serving_trace_chart() -> None:
    trace = {}
    with (HERE / "mi325x_trace_per_step.csv").open() as f:
        for r in csv.DictReader(f):
            trace[(r["window"], r["arm"])] = {
                k: float(r[k])
                for k in (
                    "step_wall_ms",
                    "step_kernel_ms",
                    "moe_w13_ms",
                    "moe_w2_ms",
                    "moe_quant_ms",
                    "moe_route_reduce_ms",
                    "comm_ms",
                    "attention_mla_ms",
                    "dense_gemm_ms",
                    "other_ms",
                    "moe_pct_of_wall",
                )
            }

    W, H = 1080, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .sec { font-size: 11px; font-weight: 700; fill: #334155; }",
        "  .axis { stroke: #64748b; stroke-width: 1.2; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .note { font-size: 10px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: 2-GPU EP2 Serving Step Breakdown (Relative to Baseline) ---
    lx0, ly0 = 32, 68
    bar_x = lx0 + 106
    max_bw = 280
    svg.append(f'<text x="{lx0}" y="28" class="title">2×MI325X TP2/EP2 Serving Step Breakdown (Relative to Baseline)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Each window scaled so MXFP4-W4A16 = 100% (actual step ms shown on right)</text>')

    # Reference ticks at 0%, 50%, 100%
    for frac, tlbl in ((0.0, "0%"), (0.5, "50%"), (1.0, "100% (baseline)")):
        gx = bar_x + frac * max_bw
        cls = "axis" if frac == 0.0 else "grid"
        svg.append(f'<line x1="{gx:.1f}" y1="{ly0-2}" x2="{gx:.1f}" y2="348" class="{cls}"/>')
        anchor = "middle" if frac < 1.0 else "middle"
        svg.append(f'<text x="{gx:.1f}" y="363" text-anchor="{anchor}" class="note">{tlbl}</text>')

    windows = [
        ("prefill_8k", "Prefill 8K"),
        ("decode_c32", "Decode C32"),
        ("decode_c64", "Decode C64"),
    ]
    arm_rows = [("strong_a16", "MXFP4-W4A16"), ("exact_fp8", "MXFP4-W4A8"), ("packed_int4", "INT4-W4A8")]
    seg_colors = [
        ("MoE W13+W2", "#dc2626"),
        ("MoE Quant+Route", "#f59e0b"),
        ("Comm", "#8b5cf6"),
        ("Attn+Dense+Other", "#94a3b8"),
    ]

    cur_y = ly0
    for w_idx, (wkey, wtitle) in enumerate(windows):
        base_wall = trace[(wkey, "strong_a16")]["step_wall_ms"]
        svg.append(f'<text x="{lx0}" y="{cur_y+12}" class="tick" font-weight="700">{wtitle}</text>')
        cur_y += 19
        for akey, albl in arm_rows:
            d = trace[(wkey, akey)]
            wall = d["step_wall_ms"]
            k_tot = d["step_kernel_ms"]
            scale = (wall / base_wall) * max_bw / max(k_tot, 1e-6)
            segs = [
                (d["moe_w13_ms"] + d["moe_w2_ms"], "#dc2626"),
                (d["moe_quant_ms"] + d["moe_route_reduce_ms"], "#f59e0b"),
                (d["comm_ms"], "#8b5cf6"),
                (d["attention_mla_ms"] + d["dense_gemm_ms"] + d["other_ms"], "#94a3b8"),
            ]
            svg.append(f'<text x="{bar_x-8}" y="{cur_y+13}" text-anchor="end" class="tick">{albl}</text>')
            sx = bar_x
            for sv, col in segs:
                sw = sv * scale
                if sw > 0.4:
                    svg.append(f'<rect x="{sx:.1f}" y="{cur_y}" width="{sw:.1f}" height="17" fill="{col}" stroke="#ffffff" stroke-width="0.6"/>')
                sx += sw
            sp = base_wall / wall
            sp_txt = f" ({sp:.2f}×)" if akey != "strong_a16" else ""
            unit_txt = f"{wall:.1f} ms" if wkey == "prefill_8k" else f"{wall:.2f} ms"
            svg.append(f'<text x="{sx+6:.1f}" y="{cur_y+12.5}" class="val">{unit_txt}{sp_txt}</text>')
            cur_y += 22
        if w_idx < 2:
            svg.append(f'<line x1="{lx0}" y1="{cur_y+3}" x2="538" y2="{cur_y+3}" class="grid"/>')
            cur_y += 10

    leg_x = lx0
    leg_y = 396
    leg_steps = [106, 132, 68, 120]
    for (lbl, col), step in zip(seg_colors, leg_steps):
        svg.append(f'<rect x="{leg_x}" y="{leg_y-9}" width="11" height="11" fill="{col}" rx="2"/>')
        svg.append(f'<text x="{leg_x+15}" y="{leg_y}" class="tick">{lbl}</text>')
        leg_x += step

    # Vertical panel divider
    svg.append('<line x1="554" y1="20" x2="554" y2="402" stroke="#e2e8f0" stroke-width="1"/>')

    # --- Right panel: Step Gap Breakdown (MXFP4-W4A8 − INT4-W4A8) ---
    rx0 = 574
    lbl_x = 668
    zero_x = 800
    svg.append(f'<text x="{rx0}" y="28" class="title">Step Gap Breakdown: MXFP4-W4A8 − INT4-W4A8</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">Right (+): MXFP4-W4A8 slower · Left (−): INT4-W4A8 slower</text>')

    def delta_comp(wkey: str):
        e = trace[(wkey, "exact_fp8")]
        i = trace[(wkey, "packed_int4")]
        return {
            "net": e["step_wall_ms"] - i["step_wall_ms"],
            "w13": e["moe_w13_ms"] - i["moe_w13_ms"],
            "w2": e["moe_w2_ms"] - i["moe_w2_ms"],
            "quant": e["moe_quant_ms"] - i["moe_quant_ms"],
            "comm": e["comm_ms"] - i["comm_ms"],
        }

    dp = delta_comp("prefill_8k")
    d32 = delta_comp("decode_c32")
    d64 = delta_comp("decode_c64")

    # Top sub-panel: Prefill 8K diverging bars (single window = unified amber-orange)
    py_top = 74
    prefill_col = "#ea580c"
    svg.append(f'<rect x="{rx0}" y="{py_top-9}" width="10" height="10" fill="{prefill_col}" rx="2"/>')
    svg.append(f'<text x="{rx0+15}" y="{py_top}" class="sec">Prefill 8K (Net {dp["net"]:+.2f} ms)</text>')
    svg.append(f'<text x="{zero_x}" y="{py_top}" text-anchor="middle" class="note">0</text>')
    p_scale = 3.2  # px per ms
    p_rows = [
        ("W13 GEMM", dp["w13"]),
        ("W2 GEMM", dp["w2"]),
        ("Act Quant", dp["quant"]),
        ("Comm (wait)", dp["comm"]),
    ]
    y_axis_top = py_top + 8
    y_axis_bot = py_top + 8 + len(p_rows) * 24 - 4
    svg.append(f'<line x1="{zero_x}" y1="{y_axis_top}" x2="{zero_x}" y2="{y_axis_bot}" class="axis"/>')
    for idx, (clbl, val) in enumerate(p_rows):
        ry = py_top + 11 + idx * 24
        svg.append(f'<text x="{lbl_x}" y="{ry+12}" text-anchor="end" class="tick">{clbl}</text>')
        bw = abs(val) * p_scale
        if val >= 0:
            w_draw = max(bw, 2.5)
            svg.append(f'<rect x="{zero_x:.1f}" y="{ry}" width="{w_draw:.1f}" height="15" fill="{prefill_col}" rx="2.5"/>')
            svg.append(f'<text x="{zero_x + w_draw + 6:.1f}" y="{ry+11.5}" class="val">{val:+.2f} ms</text>')
        else:
            bx = zero_x - bw
            svg.append(f'<rect x="{bx:.1f}" y="{ry}" width="{bw:.1f}" height="15" fill="{prefill_col}" rx="2.5"/>')
            svg.append(f'<text x="{bx - 6:.1f}" y="{ry+11.5}" text-anchor="end" class="val">{val:+.2f} ms</text>')

    # Divider
    svg.append(f'<line x1="{rx0}" y1="188" x2="{W-24}" y2="188" class="grid"/>')

    # Bottom sub-panel: Decode C32 & C64 paired diverging bars (matching blue / teal legend & bars)
    dy_top = 208
    c32_col = "#2563eb"
    c64_col = "#0d9488"
    svg.append(f'<text x="{rx0}" y="{dy_top}" class="sec">Steady Decode: C32 ({d32["net"]:+.2f} ms) &amp; C64 ({d64["net"]:+.2f} ms)</text>')
    svg.append(f'<rect x="930" y="{dy_top-9}" width="10" height="10" fill="{c32_col}" rx="2"/>')
    svg.append(f'<text x="945" y="{dy_top}" class="note" font-weight="600">C32</text>')
    svg.append(f'<rect x="984" y="{dy_top-9}" width="10" height="10" fill="{c64_col}" rx="2"/>')
    svg.append(f'<text x="999" y="{dy_top}" class="note" font-weight="600">C64</text>')

    d_scale = 48.0  # px per ms
    d_rows = [
        ("W13 GEMM", d32["w13"], d64["w13"]),
        ("W2 GEMM", d32["w2"], d64["w2"]),
        ("Act Quant", d32["quant"], d64["quant"]),
        ("Comm (wait)", d32["comm"], d64["comm"]),
    ]
    dy_axis_top = dy_top + 10
    dy_axis_bot = dy_top + 10 + len(d_rows) * 32 - 4
    svg.append(f'<line x1="{zero_x}" y1="{dy_axis_top}" x2="{zero_x}" y2="{dy_axis_bot}" class="axis"/>')
    for idx, (clbl, v32, v64) in enumerate(d_rows):
        ry = dy_top + 12 + idx * 32
        svg.append(f'<text x="{lbl_x}" y="{ry+15}" text-anchor="end" class="tick">{clbl}</text>')
        for sub_i, (val, col) in enumerate(((v32, c32_col), (v64, c64_col))):
            by = ry + sub_i * 12
            bw = abs(val) * d_scale
            if val >= 0:
                w_draw = max(bw, 2.5)
                svg.append(f'<rect x="{zero_x:.1f}" y="{by}" width="{w_draw:.1f}" height="10" fill="{col}" rx="2"/>')
                svg.append(f'<text x="{zero_x + w_draw + 6:.1f}" y="{by+8.5}" class="val" style="font-size:9.5px">{val:+.2f} ms</text>')
            else:
                bx = zero_x - bw
                svg.append(f'<rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="10" fill="{col}" rx="2"/>')
                svg.append(f'<text x="{bx - 6:.1f}" y="{by+8.5}" text-anchor="end" class="val" style="font-size:9.5px">{val:+.2f} ms</text>')

    # Bottom note card on right
    c64_a16_gemm = trace[("decode_c64", "strong_a16")]["moe_w13_ms"] + trace[("decode_c64", "strong_a16")]["moe_w2_ms"]
    c64_i4_gemm = trace[("decode_c64", "packed_int4")]["moe_w13_ms"] + trace[("decode_c64", "packed_int4")]["moe_w2_ms"]
    svg.append(f'<rect x="{rx0}" y="356" width="{W-rx0-24}" height="44" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(
        f'<text x="{rx0+10}" y="374" class="note">• EP2 C64 MoE W13+W2: W4A16 {c64_a16_gemm:.2f} → INT4 {c64_i4_gemm:.2f} ms (no E384 M64 dip).</text>'
    )
    svg.append(f'<text x="{rx0+10}" y="391" class="note">• Decode quant gap is only +0.03 ms; negative Comm = extra INT4 wait.</text>')

    svg.append("</svg>")
    (HERE / "fig3b_mi325x_serving_trace.svg").write_text("\n".join(svg))


def generate_teacher_forcing_chart() -> None:
    from collections import defaultdict

    summary = {}
    with (HERE / "mi325x_teacher_forcing_summary.csv").open() as f:
        for r in csv.DictReader(f):
            summary[r["arm"]] = r

    by_arm_layer_l2 = defaultdict(list)
    by_arm_layer_ov = defaultdict(list)
    with (HERE / "mi325x_teacher_forcing_layers.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["arm"], int(r["layer"]))
            by_arm_layer_l2[key].append(float(r["hidden_relative_l2"]))
            by_arm_layer_ov[key].append(float(r["route_overlap_fraction"]))

    W, H = 1080, 430
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .sec { font-size: 11px; font-weight: 700; fill: #334155; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .note { font-size: 10px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    arms = [
        ("exact-fp8-token", "MXFP4-W4A8 (per-token act)", "#2563eb", ""),
        ("exact-fp8-k128", "MXFP4-W4A8 (group-128 act)", "#0d9488", "5,3"),
        ("packed-int4", "INT4-W4A8 (CK, per-token act)", "#d97706", ""),
    ]

    # --- Left panel: 40-layer mean hidden relative L2 ---
    lx0, ly0, lw, lh = 60, 66, 435, 228
    ymax = 0.25

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / ymax * lh

    svg.append('<text x="32" y="28" class="title">40-Layer Residual Relative L2 vs W4A16 (16 Prompts, 1×352)</text>')
    svg.append('<text x="32" y="45" class="subtitle">W4A16 repeat = 0% at all layers; residual stream dilutes L0 error to 1.3% / 3.1%</text>')

    for yv in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv*100:.0f}%</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    for layer in (0, 10, 20, 30, 39):
        xx = lx0 + (layer / 39.0) * lw
        svg.append(f'<text x="{xx:.1f}" y="{ly0+lh+17}" text-anchor="middle" class="tick">L{layer}</text>')

    for arm, lbl, col, dash in arms:
        pts = []
        for layer in range(40):
            xx = lx0 + (layer / 39.0) * lw
            vv = fmean(by_arm_layer_l2[(arm, layer)])
            pts.append((xx, ly_of(vv)))
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        end_v = fmean(by_arm_layer_l2[(arm, 39)])
        dy = -8 if arm == "packed-int4" else (-9 if arm == "exact-fp8-k128" else 13)
        svg.append(f'<text x="{pts[-1][0]-4:.1f}" y="{pts[-1][1]+dy:.1f}" text-anchor="end" class="val" fill="{col}">{end_v*100:.1f}%</text>')

    # Two-row legend + activation quantization note box (bottom left)
    leg_pos = [(36, 338), (264, 338), (36, 358)]
    for (arm, lbl, col, dash), (lx, ly) in zip(arms, leg_pos):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.4"{dash_attr}/>')
        svg.append(f'<text x="{lx+23}" y="{ly}" class="tick">{lbl}</text>')

    svg.append('<rect x="32" y="372" width="474" height="40" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append('<text x="42" y="388" class="note">• FP8 activation quant: per-token = 1 scale/token (default);</text>')
    svg.append('<text x="51" y="404" class="note">group-128 = 1 scale per 128 hidden dims (accuracy ablation).</text>')

    # Vertical panel divider
    svg.append('<line x1="526" y1="20" x2="526" y2="412" stroke="#e2e8f0" stroke-width="1"/>')

    # --- Right top panel: 40-layer mean top-6 route overlap ---
    rx0, ry0, rw, rh = 582, 66, 466, 148
    ymin_r, ymax_r = 0.80, 1.005

    def ry_of(v: float) -> float:
        return ry0 + (ymax_r - v) / (ymax_r - ymin_r) * rh

    svg.append('<text x="546" y="28" class="title">Top-6 Expert Route Overlap &amp; Final Next-Token KL</text>')
    svg.append('<text x="546" y="45" class="subtitle">L0 = 100% (router unquantized); residual error accumulates into routing drift</text>')

    for yv in (0.80, 0.85, 0.90, 0.95, 1.00):
        yy = ry_of(yv)
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv*100:.0f}%</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    for layer in (0, 10, 20, 30, 39):
        xx = rx0 + (layer / 39.0) * rw
        svg.append(f'<text x="{xx:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="tick">L{layer}</text>')

    for arm, lbl, col, dash in arms:
        pts = []
        for layer in range(40):
            xx = rx0 + (layer / 39.0) * rw
            vv = fmean(by_arm_layer_ov[(arm, layer)])
            pts.append((xx, ry_of(vv)))
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.0"{dash_attr}/>')

    # Divider between top route plot and bottom KL bars
    svg.append('<line x1="546" y1="244" x2="1056" y2="244" class="grid"/>')
    svg.append('<text x="546" y="262" class="sec">Final Next-Token Logits KL (0 = identical to W4A16)</text>')

    # --- Right bottom panel: Mean KL horizontal bars ---
    bx0, by0, bw_max = 736, 276, 175
    kl_max = 0.028
    kl_rows = [
        ("w4a16-2", "W4A16 (repeat)", "#64748b"),
        ("exact-fp8-k128", "MXFP4-W4A8 (group-128 act)", "#0d9488"),
        ("exact-fp8-token", "MXFP4-W4A8 (per-token act)", "#2563eb"),
        ("packed-int4", "INT4-W4A8 (CK)", "#d97706"),
    ]
    for i, (arm, lbl, col) in enumerate(kl_rows):
        r = summary[arm]
        kl = float(r["mean_kl"])
        top1 = int(r["top1_agree"])
        n = int(r["samples"])
        cy = by0 + i * 33
        svg.append(f'<text x="{bx0-8}" y="{cy+13}" text-anchor="end" class="tick" font-weight="600">{lbl}</text>')
        w = max((kl / kl_max) * bw_max, 2.5 if kl == 0 else 4.0)
        svg.append(f'<rect x="{bx0}" y="{cy}" width="{w:.1f}" height="18" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{bx0+w+8:.1f}" y="{cy+13}" class="val">KL {kl:.4f} · top-1 {top1}/{n}</text>')

    svg.append("</svg>")
    (HERE / "fig4_mi325x_teacher_forcing.svg").write_text("\n".join(svg))


def generate_pareto_and_thinking_chart() -> None:
    # Left panel: GPQA 5-round (T=0) vs C64 E2E Throughput Pareto across 4 configs
    # Right panel: GPQA thinking=on (T=1, 32K cap) accuracy + 32K cap counts
    e2e_main = {}
    with (HERE / "mi325x_e2e_three_arm.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["C"]) == 64:
                e2e_main[r["arm"]] = float(r["output_tok_s"])

    g128_e2e = {}
    with (HERE / "mi325x_group128_e2e_8k1k.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["concurrency"]) == 64:
                g128_e2e = r

    gpqa5 = {}
    with (HERE / "mi325x_group128_gpqa_summary.csv").open() as f:
        for r in csv.DictReader(f):
            gpqa5[r["route"]] = (float(r["accuracy_mean_pct"]), float(r["accuracy_sample_std_pp"]))
    # Packed INT4 5-round from mi325x_gpqa_five_rounds.csv
    gpqa5["packed_int4"] = (76.77, 1.96)

    think = {}
    with (HERE / "mi325x_gpqa_thinking_summary.csv").open() as f:
        for r in csv.DictReader(f):
            think[r["route"]] = r

    think_rounds = {}
    with (HERE / "mi325x_gpqa_thinking_rounds.csv").open() as f:
        for r in csv.DictReader(f):
            think_rounds.setdefault(r["route"], []).append(r)

    W, H = 1040, 390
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
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: Pareto scatter (C64 Output tok/s vs GPQA 5-round T=0) ---
    lx0, ly0, lw, lh = 64, 68, 430, 240
    xmin, xmax = 600.0, 1100.0
    ymin, ymax = 73.0, 81.0

    def lx_of(v: float) -> float:
        return lx0 + (v - xmin) / (xmax - xmin) * lw

    def ly_of(v: float) -> float:
        return ly0 + (ymax - v) / (ymax - ymin) * lh

    svg.append(f'<text x="{lx0}" y="28" class="title">MI325X Precision-Throughput Pareto (C64 E2E vs GPQA 5-Round)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">group-128 recovers +1.72 pp GPQA but cuts C64 throughput by 23.5% (below W4A16)</text>')

    for yv in (74, 76, 78, 80):
        yy = ly_of(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xv in (650, 750, 850, 950, 1050):
        xx = lx_of(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0+lh}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick">{xv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+38}" text-anchor="middle" class="tick">C64 Output Throughput (tok/s, 8K/1K)</text>')

    pts = [
        ("MXFP4-W4A8 (group-128)", float(g128_e2e["group128_output_tok_s"]), gpqa5["exact_fp8_group128"][0], gpqa5["exact_fp8_group128"][1], "#0d9488", 10, 26),
        ("MXFP4-W4A16", e2e_main["baseline"], gpqa5["strong_a16"][0], gpqa5["strong_a16"][1], "#64748b", 10, -22),
        ("MXFP4-W4A8 (per-token)", e2e_main["candidate"], gpqa5["exact_fp8_token"][0], gpqa5["exact_fp8_token"][1], "#2563eb", -10, 24),
        ("INT4-W4A8 (CK)", e2e_main["int4"], gpqa5["packed_int4"][0], gpqa5["packed_int4"][1], "#d97706", -10, -14),
    ]
    for lbl, x, y, sd, col, dx, dy in pts:
        px, py = lx_of(x), ly_of(y)
        y1, y2 = ly_of(y + sd), ly_of(y - sd)
        svg.append(f'<line x1="{px:.1f}" y1="{y1:.1f}" x2="{px:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.6" stroke-opacity="0.65"/>')
        svg.append(f'<line x1="{px-4:.1f}" y1="{y1:.1f}" x2="{px+4:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="1.4"/>')
        svg.append(f'<line x1="{px-4:.1f}" y1="{y2:.1f}" x2="{px+4:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.4"/>')
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        anchor = "end" if dx < 0 else "start"
        svg.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" class="val" fill="{col}">{lbl}</text>')
        svg.append(f'<text x="{px+dx:.1f}" y="{py+dy+12:.1f}" text-anchor="{anchor}" class="subtitle">{x:.0f} tok/s · {y:.2f}%</text>')

    # --- Right panel: GPQA Diamond thinking=on (3 rounds x 198 items, T=1.0, 32K cap) ---
    rx0, ry0, rw, rh = 568, 68, 430, 195
    svg.append(f'<text x="{rx0}" y="28" class="title">GPQA Diamond Thinking-On (3 Rounds × 198, T=1.0)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">1,782 responses total; 3-route means within 0.34 pp, 0 periodic loops</text>')

    tymin, tymax = 80.0, 94.0

    def ty_of(v: float) -> float:
        return ry0 + (tymax - v) / (tymax - tymin) * rh

    for yv in (80, 84, 88, 92):
        yy = ty_of(yv)
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    t_routes = [
        ("strong_a16", "MXFP4-W4A16", "#64748b"),
        ("exact_fp8", "MXFP4-W4A8", "#2563eb"),
        ("packed_int4", "INT4-W4A8", "#d97706"),
    ]
    bw = 64
    step = rw / len(t_routes)
    mean_comps = []
    for i, (key, lbl, col) in enumerate(t_routes):
        r = think[key]
        rs = think_rounds[key]
        acc = float(r["accuracy_mean_pct"])
        sd = float(r["accuracy_sample_sd_pp"])
        capped = sum(int(x["length_capped"]) for x in rs)
        mean_c = fmean(float(x["completion_tokens_mean"]) for x in rs)
        mean_comps.append(mean_c)
        cx = rx0 + i * step + step / 2
        by = ty_of(acc)
        bh = ry0 + rh - by
        svg.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        y_hi, y_lo = ty_of(acc + sd), ty_of(acc - sd)
        svg.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.5"/>')
        svg.append(f'<line x1="{cx-5:.1f}" y1="{y_hi:.1f}" x2="{cx+5:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.3"/>')
        svg.append(f'<line x1="{cx-5:.1f}" y1="{y_lo:.1f}" x2="{cx+5:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{y_hi-6:.1f}" text-anchor="middle" class="val">{acc:.2f}% ± {sd:.2f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick" font-weight="600">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+31}" text-anchor="middle" class="subtitle">32K cap: {capped}/594</text>')

    svg.append(f'<rect x="{rx0}" y="316" width="{rw}" height="52" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{rx0+12}" y="336" class="val">3-Round Long-CoT Health (594/594 reasoning emitted per route):</text>')
    svg.append(f'<text x="{rx0+12}" y="355" class="tick">Mean completion: {mean_comps[0]:,.0f} / {mean_comps[1]:,.0f} / {mean_comps[2]:,.0f} tok · Exact loops: 0 / 0 / 0</text>')

    svg.append("</svg>")
    (HERE / "fig5_mi325x_group128_and_thinking.svg").write_text("\n".join(svg))


def generate_h200_ncu_breakdown_chart() -> None:
    # Compute exact per-stage breakdown directly from h200_ep4_three_way_ncu.csv
    summaries = {}
    kernels = {}
    with (HERE / "h200_ep4_three_way_ncu.csv").open() as f:
        for r in csv.DictReader(f):
            key = (int(r["M"]), r["arm"])
            if r["row_type"] == "summary":
                summaries[key] = r
            elif r["row_type"] == "kernel":
                kernels.setdefault(key, []).append(r)

    def split_stages(m: int, arm: str) -> tuple[float, float, float, float]:
        ks = kernels[(m, arm)]
        gemms = []
        mid = 0.0
        other = 0.0
        # For cutlass, there are two dynamic_per_token_scaled_fp8_quant kernels:
        # id=0 is pre-W13 input quant (other), the later one after act_and_mul is mid-stage quant.
        seen_first_gemm = False
        for r in ks:
            name = r["kernel_name"]
            us = float(r["kernel_us"])
            is_gemm = (
                "marlin_moe_wna16::Marlin" in name
                or "cutlass::device_kernel" in name
                or name.startswith("void humming<")
            )
            if is_gemm:
                gemms.append(us)
                seen_first_gemm = True
            elif (
                "_swiglu_limit_pad_aware_kernel" in name
                or "act_and_mul_kernel" in name
                or "process_input_kernel" in name
                or (seen_first_gemm and "dynamic_per_token_scaled_fp8_quant" in name)
            ):
                mid += us
            else:
                other += us
        assert len(gemms) == 2, (m, arm, len(gemms))
        return gemms[0], gemms[1], mid, other

    W, H = 1080, 408
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10.5px; fill: #4b5563; }",
        "  .note { font-size: 9.6px; fill: #374151; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .seg { font-size: 9.2px; font-weight: 700; fill: #ffffff; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    seg_colors = [
        ("W13 GEMM", "#2563eb"),
        ("W2 GEMM", "#0d9488"),
        ("Mid Act + Quant", "#dc2626"),
        ("Pre/Post &amp; Route", "#94a3b8"),
    ]
    arm_labels = [
        ("marlin", "MXFP4-W4A16", "(Marlin)"),
        ("cutlass", "INT4-W4A8", "(CUTLASS)"),
        ("humming", "MXFP4-W4A8", "(Humming)"),
    ]

    def draw_panel(x0: int, panel_w: int, m: int, xmax: float, ticks: tuple[int, ...], title: str, subtitle: str) -> None:
        svg.append(f'<text x="{x0}" y="28" class="title">{title}</text>')
        svg.append(f'<text x="{x0}" y="45" class="subtitle">{subtitle}</text>')
        bx0 = x0 + 102
        bw = panel_w - 155
        y0 = 72
        row_step = 66
        bh = 28

        for tv in ticks:
            tx = bx0 + (tv / xmax) * bw
            svg.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+row_step*3-10}" class="grid"/>')
            svg.append(f'<text x="{tx:.1f}" y="{y0+row_step*3+6}" text-anchor="middle" class="tick">{tv}</text>')
        svg.append(f'<line x1="{bx0}" y1="{y0+row_step*3-10}" x2="{bx0+bw}" y2="{y0+row_step*3-10}" class="axis"/>')
        svg.append(f'<line x1="{bx0}" y1="{y0}" x2="{bx0}" y2="{y0+row_step*3-10}" class="axis"/>')
        svg.append(f'<text x="{bx0+bw/2:.1f}" y="{y0+row_step*3+23}" text-anchor="middle" class="subtitle">Kernel duration sum (μs, NCU single-call profile)</text>')

        for i, (arm, lbl, backend_lbl) in enumerate(arm_labels):
            cy = y0 + i * row_step + 10
            w13, w2, mid, oth = split_stages(m, arm)
            tot = w13 + w2 + mid + oth
            s = summaries[(m, arm)]
            svg.append(f'<text x="{bx0-8}" y="{cy+12}" text-anchor="end" class="tick" font-weight="700">{lbl}</text>')
            svg.append(f'<text x="{bx0-8}" y="{cy+25}" text-anchor="end" class="subtitle">{backend_lbl}</text>')
            cur_x = bx0
            for val, (_, col) in zip((w13, w2, mid, oth), seg_colors):
                sw = (val / xmax) * bw
                if sw > 0.5:
                    svg.append(f'<rect x="{cur_x:.1f}" y="{cy}" width="{sw:.1f}" height="{bh}" fill="{col}" rx="2"/>')
                    if sw >= 34:
                        svg.append(f'<text x="{cur_x+sw/2:.1f}" y="{cy+17.5}" text-anchor="middle" class="seg">{val:.0f}</text>')
                cur_x += sw
            svg.append(f'<text x="{cur_x+6:.1f}" y="{cy+17.5}" class="val">{tot:.0f} μs</text>')
            if m == 16:
                meta = f'HBM BW {float(s["eff_hbm_bw_gbs"]):.0f} GB/s ({float(s["dram_peak_pct"]):.1f}%) · {int(s["kernel_count"])} kernels'
            else:
                meta = f'GEMM {w13+w2:.0f} μs · Non-GEMM {mid+oth:.0f} μs · AI {float(s["arithmetic_intensity_flop_per_dram_byte"]):.0f} FLOPs/B'
            svg.append(f'<text x="{bx0}" y="{cy+bh+14}" class="subtitle">{meta}</text>')

    draw_panel(
        34, 495, 16, 250.0, (0, 50, 100, 150, 200, 250),
        "M=16 Decode Kernel Split (1×H200 EP4, 96 Experts)",
        "Same ~405–430 MB DRAM; Humming W13/W2 hit 77%/68% peak BW",
    )
    draw_panel(
        556, 495, 8192, 4300.0, (0, 1000, 2000, 3000, 4000),
        "M=8192 Prefill Kernel Split (1×H200 EP4, 96 Experts)",
        "CUTLASS &amp; Humming GEMMs tie (1,231 vs 1,242 μs); gap is Mid Act+Quant",
    )

    # Shared Legend + Ridge Point Note at bottom
    lx = 34
    for i, (lbl, col) in enumerate(seg_colors):
        px = lx + i * 165
        svg.append(f'<rect x="{px}" y="314" width="12" height="12" fill="{col}" rx="2"/>')
        svg.append(f'<text x="{px+17}" y="324" class="tick" font-weight="600">{lbl}</text>')

    svg.append(f'<rect x="34" y="338" width="1012" height="54" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="46" y="357" class="note">• H200 nominal ridge points (4.8 TB/s): BF16 ~206 FLOPs/B · FP8 ~412 FLOPs/B (clock-dependent under natural boost 1890–1965 MHz).</text>')
    svg.append(f'<text x="46" y="376" class="note">• M=8192 W13/W2 GEMM AI = 392/363 (CUTLASS) vs 407/384 (Humming); extra 1.01 GB mid-stage DRAM traffic pulls CUTLASS whole-MoE AI to 234 FLOPs/B.</text>')

    svg.append("</svg>")
    (HERE / "fig6_h200_ncu_breakdown.svg").write_text("\n".join(svg))


def generate_moe_three_paths_dataflow_chart() -> None:
    W, H = 1080, 446
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 14px; font-weight: 700; }",
        "  .subtitle { font-size: 10.5px; fill: #6b7280; }",
        "  .colhdr { font-size: 11px; font-weight: 700; fill: #334155; }",
        "  .lanehdr { font-size: 11px; font-weight: 700; fill: #ffffff; }",
        "  .boxtitle { font-size: 10.5px; font-weight: 700; fill: #1e293b; }",
        "  .boxsub { font-size: 9.8px; fill: #475569; }",
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 9.5px; fill: #0f172a; }",
        "  .note { font-size: 10px; fill: #334155; }",
        "</style>",
        '<defs>',
        '  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>',
        '  </marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="32" y="28" class="title">MI325X (gfx942) Three MXFP4 MoE GEMM Paths — Where Does the K32 Block Scale Go?</text>',
        '<text x="32" y="45" class="subtitle">All three start from identical MXFP4 checkpoints (E2M1 + K32 E8M0 scale); they differ in how block scales meet MFMA</text>',
    ]

    # Column headers
    cols = [
        (32, 136, "Path / Weight Error"),
        (182, 200, "1. Load-Time Prep"),
        (404, 210, "2. Runtime Storage (HBM)"),
        (636, 204, "3. K-Loop Register Decode"),
        (862, 188, "4. MFMA &amp; Epilogue Scale"),
    ]
    for cx, cw, chdr in cols:
        svg.append(f'<rect x="{cx}" y="60" width="{cw}" height="24" fill="#f1f5f9" rx="4"/>')
        svg.append(f'<text x="{cx+cw/2:.1f}" y="76" text-anchor="middle" class="colhdr">{chdr}</text>')

    lanes = [
        {
            "y": 96, "h": 88, "accent": "#64748b", "bg": "#f8fafc", "border": "#cbd5e1",
            "name": "MXFP4-W4A16", "sub": "Baseline · 0 wt err",
            "b1": ("Keep Raw MXFP4", "No requantization", "Tile-tuned AITER Triton"),
            "b2": ("Raw E2M1 + K32 E8M0", "uint8 [E,N,K/2] + [E,N,K/32]", "Activation stays BF16"),
            "b3": ("Unpack FP4 × s_b → BF16", "Block scale applied in K-loop", "High VALU (44.2% HBM @M16)"),
            "b4": ("BF16 MFMA (1× Peak)", "FP32 accumulate", "No extra epilogue scale"),
        },
        {
            "y": 196, "h": 92, "accent": "#2563eb", "bg": "#eff6ff", "border": "#bfdbfe",
            "name": "MXFP4-W4A8", "sub": "Triton · 0 wt err",
            "b1": ("Row Exponent Folding", "Audit span ≤ 11 (max 7)", "Precompute base + 2^ref; free E8M0"),
            "b2": ("Raw E2M1 + K32 Base", "uint8 [E,N,K/2] + base [E,N,K/32]", "Per-token FP8 activation (s_A)"),
            "b3": ("SWAR v_perm + v_add", "Fold delta into E4M3 exponent", "16 inst / 8 FP8, 0 byte carry"),
            "b4": ("FP8 MFMA (2× Peak)", "FP32 acc + fused clamp10", "× s_A[m] × 2^ref[n] once"),
        },
        {
            "y": 300, "h": 88, "accent": "#d97706", "bg": "#fffbeb", "border": "#fde68a",
            "name": "INT4-W4A8", "sub": "CK · 12.9% W13 L2",
            "b1": ("MSE Clip → INT4 [-7,7]", "160 K32 scales → 1 row scale", "Tile [16,32] shuffle + word repack"),
            "b2": ("Packed INT4 + Row s_W", "uint32 [E,N,K/8] + FP32 [E,N,1]", "Per-token FP8 activation (s_A)"),
            "b3": ("CK ISA INT4 → FP8", "byte0+2 / byte1+3 paired unpack", "Lowest VALU/MFMA (3.78 @8K)"),
            "b4": ("FP8 MFMA (2× Peak)", "FP32 acc + fused clamp10", "× s_A[m] × s_W[n] once"),
        },
    ]

    for ln in lanes:
        y, h = ln["y"], ln["h"]
        # Lane label pill
        svg.append(f'<rect x="32" y="{y}" width="136" height="{h}" fill="{ln["accent"]}" rx="6"/>')
        svg.append(f'<text x="100" y="{y+h/2-4:.1f}" text-anchor="middle" class="lanehdr">{ln["name"]}</text>')
        svg.append(f'<text x="100" y="{y+h/2+14:.1f}" text-anchor="middle" class="boxsub" style="fill:#e2e8f0">{ln["sub"]}</text>')

        boxes = [
            (182, 200, ln["b1"]),
            (404, 210, ln["b2"]),
            (636, 204, ln["b3"]),
            (862, 188, ln["b4"]),
        ]
        for idx, (bx, bw, (t, s1, s2)) in enumerate(boxes):
            svg.append(f'<rect x="{bx}" y="{y}" width="{bw}" height="{h}" fill="{ln["bg"]}" stroke="{ln["border"]}" stroke-width="1.2" rx="6"/>')
            svg.append(f'<text x="{bx+10}" y="{y+24}" class="boxtitle">{t}</text>')
            svg.append(f'<text x="{bx+10}" y="{y+46}" class="boxsub">{s1}</text>')
            svg.append(f'<text x="{bx+10}" y="{y+67}" class="boxsub">{s2}</text>')
            if idx < len(boxes) - 1:
                nx = boxes[idx + 1][0]
                ay = y + h / 2
                svg.append(f'<line x1="{bx+bw+2}" y1="{ay:.1f}" x2="{nx-4}" y2="{ay:.1f}" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>')

    # Bottom math takeaway box
    svg.append('<rect x="32" y="400" width="1018" height="34" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append('<text x="44" y="421" class="note">Core difference: MXFP4-W4A16 applies s_b in K-loop (BF16); MXFP4-W4A8 folds delta_b into E4M3 exponent bits; INT4-W4A8 collapses s_b into 1 row scale s_W.</text>')

    svg.append("</svg>")
    (HERE / "fig7_moe_three_paths_dataflow.svg").write_text("\n".join(svg))


def generate_expert_tp_scaling_chart() -> None:
    rows = list(csv.DictReader((HERE / "mi325x_expert_tp_scaling.csv").open()))
    topos = ["TP2/EP2", "TP2/EP-off", "TP4/EP-off", "TP8/EP-off"]
    topo_title = {
        "TP2/EP2": "TP1 (EP2)",
        "TP2/EP-off": "TP2 (EP-off)",
        "TP4/EP-off": "TP4 (EP-off)",
        "TP8/EP-off": "TP8 (EP-off)",
    }
    topo_sub = {
        "TP2/EP2": "2G · 0% pad",
        "TP2/EP-off": "2G · +11.1% pad",
        "TP4/EP-off": "4G · +33.3% pad",
        "TP8/EP-off": "8G · +77.8% pad",
    }
    by_key = {(r["topology"], int(r["C"])): r for r in rows}

    W, H = 1080, 424
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        '  .title { font-size: 13.5px; font-weight: 700; }',
        '  .subtitle { font-size: 10.5px; fill: #6b7280; }',
        '  .axis { stroke: #9ca3af; stroke-width: 1; }',
        '  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }',
        '  .tick { font-size: 10.5px; fill: #4b5563; }',
        '  .subtick { font-size: 9.5px; fill: #64748b; }',
        '  .val { font-size: 9.3px; font-weight: 600; }',
        '  .tpot { font-size: 9.2px; fill: #475569; font-weight: 600; }',
        '  .note { font-size: 9.8px; fill: #475569; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # --- Left panel: Relative speedup (%) across Expert TP1..TP8 ---
    lx0, ly0, lw, lh = 58, 74, 430, 232
    ymax_l = 100.0
    svg.append(f'<text x="{lx0}" y="28" class="title">INT4-W4A8 Gain vs MXFP4-W4A16 (default) · Expert TP1–TP8</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Output throughput gain (%, 8K/1K); plateaus at +12%–+21% on TP8 despite +77.8% pad</text>')

    for yv in (0, 20, 40, 60, 80, 100):
        yy = ly0 + lh - (yv / ymax_l) * lh
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="{"axis" if yv == 0 else "grid"}"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    c_list = [16, 32, 64]
    c_colors = {16: "#94a3b8", 32: "#2563eb", 64: "#d97706"}
    slot_l = lw / len(topos)
    bw_l, gap_l = 26, 6
    grp_l = 3 * bw_l + 2 * gap_l

    for ti, topo in enumerate(topos):
        gx = lx0 + ti * slot_l + (slot_l - grp_l) / 2
        for ci, c in enumerate(c_list):
            val = float(by_key[(topo, c)]["speedup_pct"])
            bh = (val / ymax_l) * lh
            bx = gx + ci * (bw_l + gap_l)
            by = ly0 + lh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_l}" height="{bh:.1f}" fill="{c_colors[c]}" rx="3"/>')
            svg.append(f'<text x="{bx+bw_l/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{val:.1f}%</text>')
        cx = lx0 + (ti + 0.5) * slot_l
        svg.append(f'<text x="{cx:.1f}" y="{ly0+lh+18}" text-anchor="middle" class="tick" style="font-weight:600">{topo_title[topo]}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ly0+lh+33}" text-anchor="middle" class="subtick">{topo_sub[topo]}</text>')

    # Left legend
    leg_lx = lx0 + 82
    leg_ly = ly0 + lh + 52
    for idx, c in enumerate(c_list):
        xx = leg_lx + idx * 92
        svg.append(f'<rect x="{xx}" y="{leg_ly-9}" width="11" height="11" fill="{c_colors[c]}" rx="2"/>')
        svg.append(f'<text x="{xx+16}" y="{leg_ly}" class="tick">C{c}</text>')

    # --- Right panel: C64 Total Throughput + Per-GPU Efficiency + C16 TPOT ---
    rx0, ry0, rw, rh = 564, 74, 444, 232
    ymax_r = 2100.0
    ymax_pg = 700.0
    svg.append(f'<text x="{rx0}" y="28" class="title">C64 Throughput, Per-GPU Efficiency &amp; C16 TPOT</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">Bars: total C64 tok/s (left) · Teal line: INT4 tok/s/GPU (right) · Labels: C16 TPOT</text>')

    for yv in (0, 500, 1000, 1500, 2000):
        yy = ry0 + rh - (yv / ymax_r) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="{"axis" if yv == 0 else "grid"}"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0+rw}" y1="{ry0}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="#0f766e" stroke-width="1"/>')

    for pv in (0, 175, 350, 525, 700):
        yy = ry0 + rh - (pv / ymax_pg) * rh
        svg.append(f'<text x="{rx0+rw+8}" y="{yy+4:.1f}" text-anchor="start" class="tick" style="fill:#0f766e">{pv}</text>')

    slot_r = rw / len(topos)
    bw_r, gap_r = 32, 6
    grp_r = 2 * bw_r + gap_r
    line_pts = []

    for ti, topo in enumerate(topos):
        r64 = by_key[(topo, 64)]
        r16 = by_key[(topo, 16)]
        b_tps = float(r64["w4a16_default_tok_s"])
        p_tps = float(r64["int4_w4a8_tok_s"])
        pg = float(r64["int4_tok_s_per_gpu"])
        tpot16 = float(r16["int4_tpot_ms"])

        gx = rx0 + ti * slot_r + (slot_r - grp_r) / 2
        for bi, (val, col) in enumerate(((b_tps, "#94a3b8"), (p_tps, "#d97706"))):
            bh = (val / ymax_r) * rh
            bx = gx + bi * (bw_r + gap_r)
            by = ry0 + rh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+bw_r/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{val:.0f}</text>')

        cx = rx0 + (ti + 0.5) * slot_r
        py = ry0 + rh - (pg / ymax_pg) * rh
        line_pts.append((cx, py, pg))

        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+18}" text-anchor="middle" class="tick" style="font-weight:600">{topo_title[topo]}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+33}" text-anchor="middle" class="tpot">C16 TPOT {tpot16:.1f} ms</text>')

    # Teal per-GPU efficiency line + pill labels
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in line_pts)
    svg.append(f'<polyline points="{pts_str}" fill="none" stroke="#0f766e" stroke-width="2.2"/>')
    for idx, (px, py, pg) in enumerate(line_pts):
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>')
        lbl_y = py - 14 if idx < 2 else py + 17
        pw, ph = 52, 16
        svg.append(f'<rect x="{px-pw/2:.1f}" y="{lbl_y-11.5:.1f}" width="{pw}" height="{ph}" fill="#ffffff" fill-opacity="0.94" stroke="#0f766e" stroke-width="0.9" rx="3"/>')
        svg.append(f'<text x="{px:.1f}" y="{lbl_y:.1f}" text-anchor="middle" class="val" style="fill:#0f766e">{pg:.0f}/G</text>')

    # Right legend
    leg_rx = rx0 + 18
    leg_ry = ry0 + rh + 52
    svg.append(f'<rect x="{leg_rx}" y="{leg_ry-9}" width="11" height="11" fill="#94a3b8" rx="2"/>')
    svg.append(f'<text x="{leg_rx+16}" y="{leg_ry}" class="tick">MXFP4-W4A16 (default)</text>')
    svg.append(f'<rect x="{leg_rx+168}" y="{leg_ry-9}" width="11" height="11" fill="#d97706" rx="2"/>')
    svg.append(f'<text x="{leg_rx+184}" y="{leg_ry}" class="tick">INT4-W4A8 (CK)</text>')
    svg.append(f'<line x1="{leg_rx+300}" y1="{leg_ry-4}" x2="{leg_rx+316}" y2="{leg_ry-4}" stroke="#0f766e" stroke-width="2.2"/>')
    svg.append(f'<circle cx="{leg_rx+308}" cy="{leg_ry-4}" r="3.5" fill="#0f766e"/>')
    svg.append(f'<text x="{leg_rx+322}" y="{leg_ry}" class="tick" style="fill:#0f766e">INT4 tok/s/GPU</text>')

    # Bottom note
    svg.append('<rect x="32" y="384" width="1016" height="28" fill="#f8fafc" stroke="#e2e8f0" rx="5"/>')
    svg.append('<text x="44" y="402" class="note">All four topologies compare against MXFP4-W4A16 (default) (8K/1K, 3 formal rounds; EP-off not tested vs tuned). TP1/2/4: Docker; TP8: exclusive Slurm.</text>')

    svg.append("</svg>")
    (HERE / "fig8_mi325x_expert_tp_scaling.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    generate_mi325x_chart()
    generate_h200_chart()
    generate_roofline_pmc_chart()
    generate_serving_trace_chart()
    generate_teacher_forcing_chart()
    generate_pareto_and_thinking_chart()
    generate_h200_ncu_breakdown_chart()
    generate_moe_three_paths_dataflow_chart()
    generate_expert_tp_scaling_chart()
    print("Generated SVG charts.")
