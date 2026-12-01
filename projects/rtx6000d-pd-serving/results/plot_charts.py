#!/usr/bin/env python3
"""Generate RTX 6000D PD serving SVG charts directly from raw CSVs (stdlib only)."""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_sweep(filename: str):
    by_c = defaultdict(list)
    with (HERE / filename).open() as f:
        for r in csv.DictReader(f):
            by_c[int(r["concurrency_global"])].append(r)
    pts = []
    for c in sorted(by_c):
        rs = by_c[c]
        pts.append({
            "c": c,
            "tps": statistics.mean(float(x["output_throughput_tok_s"]) for x in rs),
            "tps_sd": statistics.stdev(float(x["output_throughput_tok_s"]) for x in rs),
            "ttft_s": statistics.mean(float(x["mean_ttft_ms"]) for x in rs) / 1000.0,
            "tpot_ms": statistics.mean(float(x["mean_tpot_ms"]) for x in rs),
            "goodput": statistics.mean(float(x["slo_goodput_req_s"]) for x in rs),
            "pass_pct": statistics.mean(float(x["slo_joint_pass_rate"]) for x in rs) * 100.0,
        })
    return pts


def generate_scaling_slo_chart() -> None:
    pts24 = load_sweep("pd_24gpu_16k_1k.csv")
    pts16 = load_sweep("pd_16gpu_24k_2k.csv")

    W, H = 1080, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10px; fill: #4b5563; }",
        "  .val { font-size: 9.8px; font-weight: 600; }",
        "  .gain { font-size: 9.8px; fill: #065f46; font-weight: 700; }",
        "  .warn { font-size: 9.8px; fill: #b91c1c; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    panels = [
        {
            "x0": 62, "y0": 72, "w": 430, "h": 238,
            "title": "24-GPU 4P2D · GovReport 16K/1K (P8200 + P-PHB, K5)",
            "sub": "33 formal rounds (3x4C/point), 0 failures; preferred C160 (4,482 tok/s)",
            "pts": pts24, "tps_max": 5000.0, "tps_ticks": (0, 1000, 2000, 3000, 4000, 5000),
            "ttft_max": 12.0, "pref_c": 160, "warn_c": 176,
            "note1": "Preferred C160: 4,482 tok/s · TTFT 8.00 s · TPOT 25.5 ms · Goodput 3.55 req/s",
            "note2": "C176: +1.8% tok/s (4,563) but 2/3 rounds breach 10s TTFT; goodput drops to 3.43",
        },
        {
            "x0": 584, "y0": 72, "w": 430, "h": 238,
            "title": "16-GPU 3P1D · GovReport 24K/2K (P8200 + P-PHB, K5)",
            "sub": "24 formal rounds (3x4C/point), 0 failures; preferred C112 (3,409 tok/s)",
            "pts": pts16, "tps_max": 4000.0, "tps_ticks": (0, 1000, 2000, 3000, 4000),
            "ttft_max": 12.0, "pref_c": 112, "warn_c": 128,
            "note1": "Preferred C112: 3,409 tok/s · TTFT 9.34 s · TPOT 26.0 ms · Goodput 1.32 req/s",
            "note2": "C120 leaves only 88 ms TTFT margin (9.91 s); C128 breaches SLO (10.48 s)",
        },
    ]

    for p in panels:
        x0, y0, pw, ph = p["x0"], p["y0"], p["w"], p["h"]
        pts = p["pts"]
        svg.append(f'<text x="{x0}" y="28" class="title">{p["title"]}</text>')
        svg.append(f'<text x="{x0}" y="45" class="subtitle">{p["sub"]}</text>')

        def y_tps(v):
            return y0 + ph - (v / p["tps_max"]) * ph

        def y_ttft(v):
            return y0 + ph - (v / p["ttft_max"]) * ph

        for tv in p["tps_ticks"]:
            yy = y_tps(tv)
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" class="grid"/>')
            svg.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tv}</text>')

        for sv in (0, 4, 8, 10, 12):
            yy = y_ttft(sv)
            col = "#b91c1c" if sv == 10 else "#6b7280"
            svg.append(f'<text x="{x0+pw+6}" y="{yy+3.5:.1f}" class="tick" fill="{col}">{sv}s</text>')

        # 10s TTFT SLO red line
        y10 = y_ttft(10.0)
        svg.append(f'<line x1="{x0}" y1="{y10:.1f}" x2="{x0+pw}" y2="{y10:.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{x0+6}" y="{y10-4:.1f}" class="warn">Mean TTFT SLO = 10 s</text>')

        svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" class="axis"/>')
        svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" class="axis"/>')
        svg.append(f'<line x1="{x0+pw}" y1="{y0}" x2="{x0+pw}" y2="{y0+ph}" class="axis"/>')

        xs = [x0 + 18 + i * ((pw - 36) / (len(pts) - 1)) for i in range(len(pts))]
        poly_tps = " ".join(f"{xs[i]:.1f},{y_tps(pt['tps']):.1f}" for i, pt in enumerate(pts))
        poly_ttft = " ".join(f"{xs[i]:.1f},{y_ttft(pt['ttft_s']):.1f}" for i, pt in enumerate(pts))

        svg.append(f'<polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{poly_tps}"/>')
        svg.append(f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="5,3" points="{poly_ttft}"/>')

        for i, pt in enumerate(pts):
            px = xs[i]
            yt = y_tps(pt["tps"])
            yf = y_ttft(pt["ttft_s"])
            is_pref = pt["c"] == p["pref_c"]
            is_warn = pt["c"] == p["warn_c"]
            r_dot = 5.2 if is_pref else 3.8
            svg.append(f'<circle cx="{px:.1f}" cy="{yt:.1f}" r="{r_dot}" fill="#0d9488" stroke="#ffffff" stroke-width="1.3"/>')
            fcol = "#dc2626" if is_warn else "#d97706"
            svg.append(f'<circle cx="{px:.1f}" cy="{yf:.1f}" r="{4.4 if is_warn else 3.5}" fill="{fcol}" stroke="#ffffff" stroke-width="1.2"/>')
            # X ticks (skip alternating if crowded, always show pref/warn/first/last)
            if len(pts) <= 8 or i in (0, 2, 4, 6, 8, 9, 10):
                fw = ' font-weight="700"' if is_pref else ""
                svg.append(f'<text x="{px:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick"{fw}>C{pt["c"]}</text>')
            if is_pref:
                svg.append(f'<text x="{px-6:.1f}" y="{yt-9:.1f}" text-anchor="end" class="gain">{pt["tps"]:.0f}</text>')
                svg.append(f'<text x="{px-6:.1f}" y="{yf+14:.1f}" text-anchor="end" class="val" fill="#b45309">{pt["ttft_s"]:.2f}s</text>')
            elif is_warn:
                svg.append(f'<text x="{px-4:.1f}" y="{yf-8:.1f}" text-anchor="end" class="warn">{pt["ttft_s"]:.2f}s</text>')

        # Legend
        svg.append(f'<line x1="{x0}" y1="342" x2="{x0+18}" y2="342" stroke="#0d9488" stroke-width="2.6"/>')
        svg.append(f'<text x="{x0+24}" y="346" class="tick">Output tok/s (left axis)</text>')
        svg.append(f'<line x1="{x0+160}" y1="342" x2="{x0+178}" y2="342" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{x0+184}" y="346" class="tick">Mean TTFT s (right axis)</text>')

        # Callout box
        svg.append(f'<rect x="{x0}" y="356" width="{pw+22}" height="50" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
        svg.append(f'<text x="{x0+10}" y="375" class="val" fill="#065f46">{p["note1"]}</text>')
        svg.append(f'<text x="{x0+10}" y="394" class="subtitle">{p["note2"]}</text>')

    svg.append("</svg>")
    (HERE / "fig1_pd_scaling_slo.svg").write_text("\n".join(svg))


def generate_interconnect_chart() -> None:
    W, H = 1080, 400
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .warn { font-size: 10px; fill: #b91c1c; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # Left panel: Intra-node PCIe Gen5 Hierarchy
    lx0, ly0, lw, lh = 56, 72, 430, 215
    ymax = 90.0
    svg.append(f'<text x="{lx0}" y="28" class="title">Intra-Node PCIe Gen5 Hierarchy (8×RTX 6000D, No NVLink)</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">nvbandwidth 512 MiB (GB/s) &amp; SM pointer-chase latency (μs), Node 0</text>')

    for yv in (0, 20, 40, 60, 80):
        yy = ly0 + lh - (yv / ymax) * lh
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    tiers = [
        ("PXB Pair", "[0,1]/[2,3] · 0.94 μs", 53.58, 79.24),
        ("NODE (Same NUMA)", "Cross host bridge · 1.57 μs", 32.45, 50.51),
        ("SYS (Cross NUMA)", "0↔4 / 0↔6 · 1.64 μs", 28.95, 42.10),
    ]
    gw = lw / len(tiers)
    bw = 38
    for gi, (lbl, sub, uni, bi) in enumerate(tiers):
        gx = lx0 + gi * gw + gw / 2
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+17}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ly0+lh+31}" text-anchor="middle" class="subtitle">{sub}</text>')
        for ai, (v, col) in enumerate([(uni, "#2563eb"), (bi, "#0d9488")]):
            bx = gx + (ai - 0.5) * (bw + 8) - bw / 2
            bh = (v / ymax) * lh
            by = ly0 + lh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')

    svg.append(f'<rect x="{lx0}" y="330" width="11" height="11" fill="#2563eb" rx="2"/>')
    svg.append(f'<text x="{lx0+16}" y="339" class="tick">Unidirectional CE Write (GB/s)</text>')
    svg.append(f'<rect x="{lx0+185}" y="330" width="11" height="11" fill="#0d9488" rx="2"/>')
    svg.append(f'<text x="{lx0+201}" y="339" class="tick">Bidirectional SM Sum (GB/s)</text>')
    svg.append(f'<rect x="{lx0}" y="352" width="{lw}" height="34" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{lx0+10}" y="373" class="tick">256 MiB AllReduce: TP2 7.26 · TP4 15.65 · TP8 21.07 ms (TP2 in PXB)</text>')

    # Right panel: Inter-Node RoCEv2 & Multi-P Incast
    rx0, ry0, rw, rh = 564, 72, 476, 215
    rmax = 370.0
    svg.append(f'<text x="{rx0}" y="28" class="title">Inter-Node 8×400G RoCEv2 &amp; Multi-P Incast (GB/s)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">NCCL Send/Recv GPUDirect RDMA (8 GPUs/node, 256 MiB/stream except 64 MiB peak)</text>')

    for yv in (0, 100, 200, 300):
        yy = ry0 + rh - (yv / rmax) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    roce_bars = [
        ("1 Port", "256 MiB", 48.0, "#94a3b8", None),
        ("8P · 64M", "Peak", 335.9, "#2563eb", None),
        ("1P → 1D", "8 Ports", 300.4, "#0d9488", None),
        ("2P → 1D", "Incast Sum", 305.0, "#0d9488", None),
        ("3P → 1D", "Incast Sum", 230.9, "#dc2626", "−24.3%"),
    ]
    step = rw / len(roce_bars)
    rbw = 46
    for i, (lbl, sub, v, col, tag) in enumerate(roce_bars):
        cx = rx0 + i * step + step / 2
        bh = (v / rmax) * rh
        by = ry0 + rh - bh
        svg.append(f'<rect x="{cx-rbw/2:.1f}" y="{by:.1f}" width="{rbw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
        if tag:
            svg.append(f'<text x="{cx:.1f}" y="{by-18:.1f}" text-anchor="middle" class="warn">{tag}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+17}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+31}" text-anchor="middle" class="subtitle">{sub}</text>')

    svg.append(f'<rect x="{rx0}" y="338" width="{rw}" height="48" fill="#fff7ed" stroke="#fed7aa" rx="6"/>')
    svg.append(f'<text x="{rx0+10}" y="357" class="val" fill="#9a3412">Cross-Node Takeaway (12 Node Pairs = 300.0–302.9 GB/s):</text>')
    svg.append(f'<text x="{rx0+10}" y="375" class="subtitle">• 8-port GDRDMA = 6.3× of 1-port; disjoint pairs 0% loss, 3P→1D −24.3%</text>')

    svg.append("</svg>")
    (HERE / "fig2_interconnect_and_incast.svg").write_text("\n".join(svg))


def generate_tuning_and_topology_chart() -> None:
    by_k = defaultdict(list)
    with (HERE / "pd_pp2_dp2_topology.csv").open() as f:
        for r in csv.DictReader(f):
            if r.get("eligible") == "True":
                by_k[(r["group"], int(r["concurrency"]))].append(float(r["output_throughput"]))

    def gmean(g, c):
        return statistics.mean(by_k[(g, c)])

    W, H = 1080, 410
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif; fill: #1f2937; }',
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .subtitle { font-size: 10px; fill: #6b7280; }",
        "  .axis { stroke: #6b7280; stroke-width: 1.1; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10px; fill: #4b5563; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "  .gain { font-size: 9.8px; fill: #065f46; font-weight: 700; }",
        "  .warn { font-size: 9.8px; fill: #b91c1c; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
    ]

    # Left panel: 24-GPU P-Side Optimization (C144) & D-Graph Collapse (C160)
    lx0, ly0, lw, lh = 58, 72, 448, 200
    svg.append(f'<text x="{lx0}" y="28" class="title">24-GPU 4P2D: P-Side Gains vs D-Graph Goodput Collapse</text>')
    svg.append(f'<text x="{lx0}" y="45" class="subtitle">Left: C144 P tuning (−23.7% TTFT); Right: C160 D FULL_AND_PIECEWISE (Goodput −91%)</text>')

    ymax = 4.2
    for yv in (0, 1, 2, 3, 4):
        yy = ly0 + lh - (yv / ymax) * lh
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
    svg.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" class="axis"/>')
    svg.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" class="axis"/>')

    # Goodput bars (req/s)
    opt_bars = [
        ("C144 Base", "P16640 · 9.19s", 3.167, "#94a3b8", None),
        ("C144 P8200", "No JIT · 7.87s", 3.305, "#2563eb", "+4.4%"),
        ("C144 +PHB", "P2P · 7.01s", 3.437, "#0d9488", "+8.5%"),
        ("C160 Opt", "TPOT 25.4ms", 3.537, "#0d9488", "8.07s"),
        ("C160 D-Graph", "TPOT 16.6ms", 0.309, "#dc2626", "−91.3%"),
    ]
    step = lw / len(opt_bars)
    bw = 44
    for i, (lbl, sub, v, col, tag) in enumerate(opt_bars):
        cx = lx0 + i * step + step / 2
        if i == 3:
            # separator line between C144 and C160
            sx = lx0 + 3 * step
            svg.append(f'<line x1="{sx:.1f}" y1="{ly0}" x2="{sx:.1f}" y2="{ly0+lh}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>')
        bh = (v / ymax) * lh
        by = ly0 + lh - bh
        svg.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.2f}</text>')
        if tag:
            cls = "warn" if "−" in tag else "gain"
            svg.append(f'<text x="{cx:.1f}" y="{by-18:.1f}" text-anchor="middle" class="{cls}">{tag}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ly0+lh+16}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ly0+lh+29}" text-anchor="middle" class="subtitle">{sub}</text>')

    svg.append(f'<text x="{lx0}" y="{ly0-8}" class="subtitle">SLO Goodput (req/s, TTFT≤10s &amp; TPOT≤50ms)</text>')
    svg.append(f'<rect x="{lx0}" y="324" width="{lw}" height="68" fill="#fef2f2" stroke="#fecaca" rx="6"/>')
    svg.append(f'<text x="{lx0+10}" y="343" class="val" fill="#991b1b">Why Faster D Collapses System Goodput (C160):</text>')
    svg.append(f'<text x="{lx0+10}" y="361" class="subtitle">• D FULL_AND_PIECEWISE cuts TPOT −34.5%, pushing clients into P earlier</text>')
    svg.append(f'<text x="{lx0+10}" y="378" class="subtitle">• P wait 16.9→48.2, TTFT 8.07→14.97 s; C128 still trails C160 tok/s</text>')

    # Right panel: 16-GPU 3P1D PP2 vs DP2 Topology
    rx0, ry0, rw, rh = 568, 72, 472, 200
    rmax = 3500.0
    svg.append(f'<text x="{rx0}" y="28" class="title">16-GPU 3P1D Topology Diagnosis: PP2 vs DP2 (Output tok/s)</text>')
    svg.append(f'<text x="{rx0}" y="45" class="subtitle">v0.30 server + v0.29 client (eligible=True rounds); DP2 outperforms PP2 on Decode</text>')

    for yv in (0, 1000, 2000, 3000):
        yy = ry0 + rh - (yv / rmax) * rh
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{rx0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" class="axis"/>')
    svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rh}" class="axis"/>')

    g16_pp = gmean("G1M", 128)
    g16_mix = gmean("G3M", 128)
    g16_dp = gmean("G2", 128)
    g24_pp = gmean("G4PPM", 80)
    g24_dp = gmean("G4DP", 80)

    topo_bars = [
        ("PP2 / PP2", "16K C128 · MC", g16_pp, "#64748b", None),
        ("PP2 / DP2", "16K C128 · MC", g16_mix, "#2563eb", f"+{(g16_mix/g16_pp-1)*100:.1f}%"),
        ("DP2 / DP2", "16K C128 · NIXL", g16_dp, "#0d9488", f"+{(g16_dp/g16_pp-1)*100:.1f}%"),
        ("PP2 / PP2", "24K C80 · MC", g24_pp, "#64748b", None),
        ("DP2 / DP2", "24K C80 · NIXL", g24_dp, "#0d9488", f"+{(g24_dp/g24_pp-1)*100:.1f}%"),
    ]
    tstep = rw / len(topo_bars)
    tbw = 46
    for i, (lbl, sub, v, col, tag) in enumerate(topo_bars):
        cx = rx0 + i * tstep + tstep / 2
        if i == 3:
            sx = rx0 + 3 * tstep
            svg.append(f'<line x1="{sx:.1f}" y1="{ry0}" x2="{sx:.1f}" y2="{ry0+rh}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>')
        bh = (v / rmax) * rh
        by = ry0 + rh - bh
        svg.append(f'<rect x="{cx-tbw/2:.1f}" y="{by:.1f}" width="{tbw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{cx:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
        if tag:
            svg.append(f'<text x="{cx:.1f}" y="{by-18:.1f}" text-anchor="middle" class="gain">{tag}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+16}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{ry0+rh+29}" text-anchor="middle" class="subtitle">{sub}</text>')

    svg.append(f'<rect x="{rx0}" y="324" width="{rw}" height="68" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    svg.append(f'<text x="{rx0+10}" y="343" class="val" fill="#065f46">Topology Findings (MC = Mooncake, NIXL = UCX):</text>')
    svg.append(f'<text x="{rx0+10}" y="361" class="subtitle">• Keeping P=PP2 &amp; MC fixed, switching D to DP2 adds +15.9% tok/s (TPOT 36.4→29.4 ms)</text>')
    svg.append(f'<text x="{rx0+10}" y="378" class="subtitle">• Single-node decode-only confirms DP2 &gt; PP2 (3,570 vs 3,088 tok/s at C128)</text>')

    svg.append("</svg>")
    (HERE / "fig3_tuning_and_topology.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    generate_scaling_slo_chart()
    generate_interconnect_chart()
    generate_tuning_and_topology_chart()
    print("Generated RTX 6000D SVGs.")
