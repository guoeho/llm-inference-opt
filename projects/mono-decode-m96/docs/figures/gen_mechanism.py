#!/usr/bin/env python3
"""Generate unified SVG figures for mechanism-m96-kernel.md (stdlib only)."""
import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET

# Cohesive slate + confident semantic accent palette (no washed-out pastels)
INK = "#0f172a"
BODY = "#1e293b"
MUTED = "#475569"
BORDER = "#94a3b8"
HAIRLINE = "#cbd5e1"
WHITE = "#ffffff"
PALE = "#e2e8f0"

SHARED = "#065f5b"
MINT = "#ccebe7"
SHARED_BD = "#0d9488"

ROUTED = "#1e40af"
SKY = "#d8e6fb"
ROUTED_BD = "#2563eb"

ROUTER = "#92400e"
SAND = "#fce8c5"
ROUTER_BD = "#d97706"

DANGER = "#991b1b"
DANGER_BG = "#fadbd8"
DANGER_BD = "#dc2626"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Arial, sans-serif"

_RESOURCES_PATH = Path(__file__).resolve().parents[2] / "tools" / "inspect-resources.py"
_spec = importlib.util.spec_from_file_location("inspect_resources", _RESOURCES_PATH)
_resources = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_resources)
layout_model = _resources.layout


def canvas(height, title, subtitle=None):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="900",
        height=str(height),
        viewBox=f"0 0 900 {height}",
    )
    ET.SubElement(root, "title").text = title
    # Opaque white rounded card (renders cleanly in both light & dark GitHub themes)
    ET.SubElement(
        root, "rect", x="0", y="0", width="900", height=str(height),
        rx="8", fill=WHITE, stroke=HAIRLINE, **{"stroke-width": "1"},
    )
    if subtitle is not None:
        t = ET.SubElement(
            root, "text", x="450", y="27", fill=INK,
            **{
                "text-anchor": "middle",
                "font-size": "16.5",
                "font-family": FONT,
                "font-weight": "700",
            },
        )
        t.text = title
        s = ET.SubElement(
            root, "text", x="450", y="46", fill=MUTED,
            **{
                "text-anchor": "middle",
                "font-size": "12",
                "font-family": FONT,
                "font-weight": "400",
            },
        )
        s.text = subtitle
        ET.SubElement(
            root, "line", x1="24", y1="56", x2="876", y2="56",
            stroke=HAIRLINE, **{"stroke-width": "1"},
        )
    return root


def save(filename):
    ET.indent(svg)
    ET.ElementTree(svg).write(Path(__file__).with_name(filename), encoding="utf-8")


def draw(tag, **attrs):
    return ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def box(x, y, w, h, fill, stroke, sw=1.4, rx=6, dash=None):
    attrs = dict(x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke, stroke_width=sw)
    if dash:
        attrs["stroke_dasharray"] = dash
    draw("rect", **attrs)


def accent_box(x, y, w, h, fill, stroke, accent, rx=6):
    box(x, y, w, h, fill, stroke, sw=1.0, rx=rx)
    draw("rect", x=x, y=y, width=4, height=h, rx=2, fill=accent)


def label(x, y, text, color=INK, size=13, bold=False, anchor="middle"):
    # Keep visual hierarchy readable on GitHub and narrower screens
    if size < 11:
        size = 11
    el = draw(
        "text", x=x, y=y, fill=color, text_anchor=anchor,
        font_size=size, font_family=FONT, font_weight=700 if bold else 400,
    )
    el.text = text
    return el


def pill(x, y, w, h, text, fill, fg, stroke=None, size=11.5):
    box(x, y, w, h, fill, stroke or fg, sw=0.9, rx=h / 2)
    label(x + w / 2, y + h / 2 + size * 0.35, text, fg, size, True)


def arrow(x, y, end_x, end_y, color=BODY, dashed=False, sw=1.5):
    assert (x == end_x) != (y == end_y), f"Non-orthogonal arrow: ({x},{y})->({end_x},{end_y})"
    dx = (end_x > x) - (end_x < x)
    dy = (end_y > y) - (end_y < y)
    a, b = end_x - 7 * dx, end_y - 7 * dy
    draw(
        "line", x1=x, y1=y, x2=a, y2=b, stroke=color, stroke_width=sw,
        stroke_dasharray="4 3" if dashed else "none",
    )
    draw("polygon", fill=color, points=f"{end_x},{end_y} {a - 3.8 * dy},{b + 3.8 * dx} {a + 3.8 * dy},{b - 3.8 * dx}")


def card(x, y, w, h, title, caption=None, color=INK, fill=PALE, stroke=None, tsize=13.5, sub_color=None):
    box(x, y, w, h, fill, stroke or color, sw=1.4, rx=6)
    if caption:
        label(x + w / 2, y + h / 2 - 4, title, color, tsize, True)
        label(x + w / 2, y + h / 2 + 14, caption, sub_color or MUTED, 11.5)
    else:
        label(x + w / 2, y + h / 2 + 4.5, title, color, tsize, True)


# =====================================================================
# 1. layer-launches.svg
# =====================================================================
svg = canvas(
    330,
    "One decoder layer on a TP4 rank",
    "Persistent megakernel splits major work into K1 and K2; optional KV compression/selection runs between launches",
)
label(450, 74, "From previous layer:  4-stream residuals  +  MoE output  +  24 mixing coefficients", MUTED, 11)
arrow(450, 80, 450, 96, MUTED)

# K1 container
box(24, 96, 852, 72, SKY, ROUTED_BD, sw=1.2, rx=7)
pill(38, 118, 48, 28, "K1", ROUTED, WHITE, ROUTED, 12.5)
card(102, 108, 212, 48, "Attention seam", "Update residuals + RMSNorm", ROUTED, WHITE, ROUTED_BD)
card(348, 108, 194, 48, "QKV projection", "16 query heads per rank", ROUTED, WHITE, ROUTED_BD)
card(576, 108, 284, 48, "RoPE + KV cache write", "Hand query & coeffs to K2", ROUTED, WHITE, ROUTED_BD)
arrow(314, 132, 348, 132, ROUTED)
arrow(542, 132, 576, 132, ROUTED)

# Connector between K1 and K2
draw("path", d="M718 156 V192 H644", fill="none", stroke=BORDER, stroke_width=1.5)
arrow(644, 192, 622, 192, BODY)
box(278, 174, 344, 36, SAND, ROUTER_BD, sw=1.1, rx=6)
label(450, 196, "Optional KV compression or token selection", ROUTER, 11.5, True)
draw("path", d="M278 192 H191", fill="none", stroke=BORDER, stroke_width=1.5)
arrow(191, 192, 191, 234, BODY)

# K2 container
box(24, 222, 852, 72, MINT, SHARED_BD, sw=1.2, rx=7)
pill(38, 244, 48, 28, "K2", SHARED, WHITE, SHARED, 12.5)
card(102, 234, 178, 48, "Attention + O-proj", "[M, 2048] x [5120, 2048]^T", SHARED, WHITE, SHARED_BD)
card(298, 234, 114, 48, "All-Reduce #1", "TP4 attn sum", INK, PALE, BORDER)
card(430, 234, 118, 48, "FFN seam", "mHC + RMSNorm", SHARED, WHITE, SHARED_BD)
card(566, 234, 162, 48, "MoE (shared + routed)", "FP32 acc, top-6", SHARED, WHITE, SHARED_BD)
card(746, 234, 114, 48, "All-Reduce #2", "TP4 MoE sum", INK, PALE, BORDER)
for a, b in [(280, 298), (412, 430), (548, 566), (728, 746)]:
    arrow(a, 258, b, 258, SHARED)

arrow(450, 294, 450, 308, MUTED)
label(450, 320, "To next layer:  updated residuals  +  MoE output  +  new 24 mixing coefficients", MUTED, 11)
save("layer-launches.svg")


# =====================================================================
# 2. moe-tp4.svg
# =====================================================================
svg = canvas(
    616,
    "MoE on one TP4 rank and the final All-Reduce",
    "stage_xq quantizes all M rows before routing; routed experts gather R rows from x8r using the top-6 table",
)
# Input X (BF16)
box(24, 68, 608, 42, PALE, BORDER, sw=1.2)
label(328, 94, "X after FFN seam RMSNorm   [M, 5120] BF16   (same on all 4 ranks)", INK, 13, True)

# stage_xq runs FIRST on all M rows before routing/gather
arrow(168, 110, 168, 132, SHARED)
arrow(488, 110, 488, 132, ROUTED)
card(24, 132, 288, 48, "Quantize X -> x8 (all M rows)", "[M, 5120] MXFP8 (normal order)", SHARED, MINT, SHARED_BD, 12.5)
card(344, 132, 288, 48, "Quantize X -> x8r (all M rows)", "[M, 5120] MXFP8 (even/odd order)", ROUTED, SKY, ROUTED_BD, 12.5)

# Shared column (reads all M rows directly)
arrow(168, 180, 168, 200, SHARED)
card(24, 200, 288, 46, "Shared expert (M rows)", "Reads all M rows from x8", SHARED, MINT, SHARED_BD, 12.5)
for y, t1, t2, bg in [
    (264, "Gate and up  (MXFP8)", "[M, 5120] × [576, 5120]^T -> [M, 576]", WHITE),
    (330, "SwiGLU  [M, 576]", "Clamp, BF16 round, quantize MXFP8", MINT),
    (396, "Down  (MXFP8)", "[M, 576] × [5120, 576]^T -> [M, 5120]", WHITE),
]:
    arrow(168, y - 18, 168, y, SHARED)
    card(24, y, 288, 48, t1, t2, SHARED, bg, SHARED_BD, 12.5)

# Routed column (gathers R rows AFTER router + route table)
arrow(488, 180, 488, 200, ROUTED)
card(344, 200, 288, 46, "Gather R rows from x8r", "Indexed by sorted route table", ROUTED, SKY, ROUTED_BD, 12.5)
for y, t1, t2, bg in [
    (264, "Gate and up  (MXFP4)", "[R, 5120] × [576, 5120]^T -> [R, 576]", WHITE),
    (330, "SwiGLU  [R, 576]", "Clamp, BF16 round, quantize MXFP8", SKY),
    (396, "Down  (MXFP4)", "[R, 576] × [5120, 576]^T -> [R, 5120]", WHITE),
]:
    arrow(488, y - 18, 488, y, ROUTED)
    card(344, y, 288, 48, t1, t2, ROUTED, bg, ROUTED_BD, 12.5)

# Router sidebar (reads BF16 X directly, feeds Gather and Combine)
arrow(632, 89, 676, 89, ROUTER)
card(676, 68, 200, 42, "Router", "BF16 X -> scores [M, 384]", ROUTER, SAND, ROUTER_BD, 12.5)
arrow(776, 110, 776, 198, ROUTER)
card(676, 198, 200, 50, "Top-6 route table", "Expert IDs + sort order", ROUTER, SAND, ROUTER_BD, 12.5)
arrow(676, 223, 632, 223, ROUTER, dashed=True)
arrow(776, 248, 776, 294, ROUTER, dashed=True)
card(676, 294, 200, 48, "Routing weights", "[M, 6]  (FP32)", ROUTER, SAND, ROUTER_BD, 12.5)
arrow(776, 342, 776, 462, ROUTER, dashed=True)

# Weighted combine
arrow(488, 444, 488, 462, ROUTED)
card(344, 462, 532, 46, "Weighted sum of 6 routed outputs per token",
     "Combine 6M rows in top-6 order -> [M, 5120] partial sum", ROUTED, SKY, ROUTED_BD, 12.5)

# Add & All-Reduce
arrow(168, 444, 168, 524, SHARED)
arrow(488, 508, 488, 524, ROUTED)
box(24, 524, 608, 36, PALE, BORDER, sw=1.2)
label(328, 547, "Add shared + routed on this rank   [M, 5120]", INK, 13, True)
arrow(328, 560, 328, 574, INK)
box(24, 574, 608, 34, INK, INK)
label(328, 596, "TP4 All-Reduce   (rank 0 -> 3 FP32 sum, round to BF16)", WHITE, 13, True)
arrow(632, 591, 676, 591, INK)
card(676, 574, 200, 34, "Output  [M, 5120]", None, INK, PALE, BORDER, 12.5)
save("moe-tp4.svg")


# =====================================================================
# 3. shared-grid-m42-m48.svg
# =====================================================================
svg = canvas(
    364,
    "Shared expert gate/up task grid: M42 vs M43-M48",
    "BM = 6 tokens, BN = 16 cols -> 36 tasks per row.  Original K2 launches 256 WGs (1 task max per WG).",
)
col_labels = ["0..15", "16..31", "32..47", "...", "544..559", "560..575"]
xs_grid = [148, 232, 316, 400, 452, 536]
ws_grid = [78, 78, 78, 46, 78, 78]
for idx, txt in enumerate(col_labels):
    label(xs_grid[idx] + ws_grid[idx] / 2, 78, txt, MUTED, 10.5, True)

rows_grid = [
    ("Tokens 0..5", 0, False, 88, 30),
    ("Tokens 6..11", 36, False, 124, 30),
    ("...", None, False, 160, 22),
    ("Tokens 36..41", 216, False, 188, 30),
    ("Tokens 42..47", 252, True, 234, 32),
]
for r_lbl, base, overflow, y, h in rows_grid:
    if base is None:
        label(78, y + 15, r_lbl, MUTED, 12, True)
        for idx in range(6):
            label(xs_grid[idx] + ws_grid[idx] / 2, y + 15, "...", MUTED, 12, True)
        continue
    label(78, y + h / 2 + 4, r_lbl, DANGER if overflow else BODY, 11, overflow)
    if overflow:
        draw("line", x1=24, y1=226, x2=622, y2=226, stroke=DANGER, stroke_width=1.6, stroke_dasharray="5 3")
        label(626, 222, "256 WG cliff", DANGER, 10, True, anchor="start")
    for idx, v in enumerate([base, base + 1, base + 2, None, base + 34, base + 35]):
        cx, cw = xs_grid[idx], ws_grid[idx]
        if v is None:
            label(cx + cw / 2, y + h / 2 + 4, "...", MUTED, 12, True)
            continue
        is_short = v >= 256
        fill = DANGER_BG if is_short else (SAND if overflow else MINT)
        stroke = DANGER if is_short else (ROUTER if overflow else SHARED_BD)
        fg = DANGER if is_short else (ROUTER if overflow else SHARED)
        box(cx, y, cw, h, fill, stroke, sw=1.1, rx=4)
        label(cx + cw / 2, y + h / 2 + 4, f"#{v}", fg, 11, True)

# Right summary cards
bx, bw = 640, 236
box(bx, 88, bw, 118, MINT, SHARED_BD, sw=1.2)
label(bx + bw / 2, 112, "M42:  7 x 36 = 252 tasks", SHARED, 12.5, True)
label(bx + bw / 2, 130, "Fits inside 256 workgroups", BODY, 11)
draw("rect", x=bx + 18, y=144, width=200, height=18, rx=4, fill=WHITE, stroke=BORDER, stroke_width=1)
draw("rect", x=bx + 18, y=144, width=round(200 * 252 / 256, 1), height=18, rx=3, fill=SHARED)
label(bx + bw / 2, 184, "4 idle WGs (256 - 252)", SHARED, 11, True)

box(bx, 234, bw, 110, DANGER_BG, DANGER_BD, sw=1.2)
label(bx + bw / 2, 258, "M43-M48:  8 x 36 = 288 tasks", DANGER, 12.5, True)
label(bx + bw / 2, 276, "Row 42..47 adds all 36 cols", BODY, 11)
draw("rect", x=bx + 18, y=290, width=200, height=18, rx=4, fill=WHITE, stroke=DANGER_BD, stroke_width=1)
w_ok = round(200 * 256 / 288, 1)
draw("rect", x=bx + 18, y=290, width=w_ok, height=18, rx=3, fill=ROUTER)
draw("rect", x=bx + 18 + w_ok, y=290, width=200 - w_ok, height=18, rx=3, fill=DANGER)
label(bx + bw / 2, 328, "32 WGs short -> fallback", DANGER, 11, True)

accent_box(24, 286, 594, 58, SKY, ROUTED_BD, ROUTED)
label(321, 310, "Even M = 43 triggers a full extra row (576 / 16 = 36 tasks)", ROUTED, 12.5, True)
label(321, 330, "M48 (shared0 = 288): #256-#287 wrap to WGs 32-63 in pass 2 (Section 2)", BODY, 11.5)
save("shared-grid-m42-m48.svg")


# =====================================================================
# 4. shared-gate-lds.svg
# =====================================================================
svg = canvas(
    296,
    "Shared gate projection: 40 K-steps -> 8 partial sums in LDS",
    "Each wave sums 5 interleaved K-steps in VGPRs, then writes one 16×16 FP32 tile (1,024 B)",
)
box(24, 70, 852, 58, SKY, ROUTED_BD, sw=1.2)
label(84, 95, "LDS (red)", ROUTED, 13, True)
label(84, 113, "8,192 B", MUTED, 11.5)

label(84, 154, "40 K-steps", INK, 12.5, True)
label(84, 171, "5 per wave", MUTED, 11)
label(84, 228, "VGPRs", SHARED, 12.5, True)
label(84, 245, "16 × 16 FP32", MUTED, 11)
label(84, 261, "(4 / lane)", MUTED, 11)

for wave in range(8):
    x = 186 + 88 * wave
    box(x - 32, 80, 72, 38, WHITE, ROUTED_BD, sw=1.1, rx=5)
    label(x + 4, 98, f"W{wave}", ROUTED, 12, True)
    label(x + 4, 113, "1,024 B", MUTED, 11)
    label(x, 148, f"Wave {wave}", BODY, 11.5, True)
    for step in range(5):
        draw("rect", x=x - 30 + 12.5 * step, y=156, width=9.5, height=14, rx=2, fill=SHARED)
    arrow(x, 174, x, 200, SHARED, sw=1.3)
    # Exact 16x16 grid (64x64 px, 4 px per cell)
    gx, gy = x - 32, 202
    draw("rect", x=gx, y=gy, width=64, height=64, rx=2, fill=MINT, stroke=SHARED, stroke_width=1.2)
    grid = " ".join(f"M{gx + i} {gy}v64 M{gx} {gy + i}h64" for i in range(4, 64, 4))
    draw("path", d=grid, stroke=SHARED_BD, stroke_width=0.45, opacity="0.75")
    draw("path", d=f"M{gx + 64} 234 h6 q3 0 3 -3 V136 q0 -3 -3 -3 H{x + 7} q-3 0 -3 -3",
         fill="none", stroke=ROUTED, stroke_width=1.4)
    arrow(x + 4, 130, x + 4, 118, ROUTED, sw=1.4)
save("shared-gate-lds.svg")


# =====================================================================
# 5. shared-wave-reduction.svg  (upgraded to crisp swimlane timeline!)
# =====================================================================
svg = canvas(
    262,
    "Reusing the 8,192 B LDS buffer across gate, up, and SwiGLU",
    "Three workgroup barriers order writes and reads; gate results stay in VGPRs while up overwrites LDS",
)
# Left labels
label(76, 105, "LDS (8,192 B)", INK, 12, True)
label(76, 121, "shared buffer", MUTED, 10.5)
label(76, 180, "VGPRs", SHARED, 12, True)
label(76, 196, "96 threads", MUTED, 10.5)

# LDS timeline blocks
blocks = [
    (144, 118, "Write gate", "8 waves (FP32)", MINT, SHARED, SHARED_BD),
    (284, 124, "Reduce gate", "96 threads -> reg", WHITE, SHARED, SHARED),
    (430, 118, "Write up", "8 waves (overwrite)", SKY, ROUTED, ROUTED_BD),
    (570, 124, "Reduce up", "96 threads -> reg", WHITE, ROUTED, ROUTED),
]
for bx, bw, t1, t2, fill, fg, bd in blocks:
    card(bx, 82, bw, 56, t1, t2, fg, fill, bd, 11.5)

# Barrier vertical lines
for bx, btxt in [(273, "barrier 1"), (419, "barrier 2"), (559, "barrier 3")]:
    draw("line", x1=bx, y1=70, x2=bx, y2=150, stroke=ROUTER, stroke_width=1.6, stroke_dasharray="4 3")
    pill(bx - 34, 152, 68, 22, btxt, SAND, ROUTER, ROUTER_BD, 11)

# SwiGLU final stage
arrow(694, 110, 730, 110, ROUTED)
card(730, 82, 146, 56, "SwiGLU", "SiLU(gate) x up -> BF16", WHITE, INK, INK, 12.5, sub_color="#e2e8f0")

# VGPR lifetime bar for gate values
draw("rect", x=284, y=182, width=410, height=26, rx=5, fill=MINT, stroke=SHARED_BD, stroke_width=1.1)
label(489, 199, "Gate values stay live in VGPRs (zero LDS cost)", SHARED, 11, True)
arrow(346, 138, 346, 182, SHARED, dashed=True, sw=1.3)
draw("path", d="M694 195 H803", fill="none", stroke=SHARED, stroke_width=1.5)
arrow(803, 195, 803, 138, SHARED, sw=1.5)

# Bottom caption bar
label(450, 240, "Time flows left to right.  Barrier 2 guarantees all 96 threads finish reading gate before up writes the same addresses.",
      MUTED, 10.8)
save("shared-wave-reduction.svg")


# =====================================================================
# 6. shared-mxfp8.svg
# =====================================================================
svg = canvas(
    344,
    "Two workgroups pair 16 + 16 columns for row-wise MXFP8 quantization",
    "Workgroup A writes cols 0-15 + round tag to HBM Mailbox; Workgroup B combines with its LDS cols 16-31",
)
# HBM top bar
box(24, 68, 852, 86, PALE, BORDER, sw=1.2)
label(450, 88, "Global memory (HBM)", INK, 12, True)
card(40, 98, 412, 44, "Mailbox: cols 0-15 + round tags", "32-bit value paired with 32-bit tag", SHARED, WHITE, SHARED_BD, 11.5)
card(474, 98, 386, 44, "MXFP8 for shared down", "[6, 32] FP8 + 6 scales (reused by all down WGs)", ROUTER, WHITE, ROUTER_BD, 11.5)

# Workgroup A & B
box(24, 192, 240, 132, MINT, SHARED_BD, sw=1.2)
label(144, 214, "Workgroup A (CU #1)", SHARED, 12, True)
box(282, 192, 594, 132, SKY, ROUTED_BD, sw=1.2)
label(579, 214, "Workgroup B (CU #2)", ROUTED, 12, True)

arrow(144, 192, 144, 142, SHARED)
label(154, 177, "Write + tag", SHARED, 11, True, anchor="start")
arrow(382, 142, 382, 192, SHARED)
label(392, 177, "Spin until tag matches", SHARED, 11, True, anchor="start")
arrow(768, 192, 768, 142, ROUTER)
label(758, 177, "Store FP8", ROUTER, 11, True, anchor="end")

for x, title, sub, fg, cell_fill in [
    (64, "SwiGLU tile", "Cols 0-15 (6x16)", SHARED, SHARED),
    (302, "From Mailbox (A)", "Cols 0-15 (6x16)", SHARED, SHARED),
    (462, "From B's LDS", "Cols 16-31 (6x16)", ROUTED, ROUTED),
]:
    label(x + 76, 238, title, fg, 10.8, True)
    draw("rect", x=x, y=246, width=152, height=48, rx=3, fill=cell_fill)
    grid = [f"M{x + k * 9.5} 246v48" for k in range(17)]
    grid.extend(f"M{x} {246 + i}h152" for i in range(8, 48, 8))
    draw("path", d=" ".join(grid), stroke=WHITE, stroke_width=0.9)
    label(x + 76, 310, sub, BODY, 10)

arrow(618, 270, 648, 270, ROUTER)
card(648, 238, 210, 66, "Quantize each row", "32 FP8 + 1 scale per row (6 rows)", ROUTER, SAND, ROUTER_BD, 11.5)
save("shared-mxfp8.svg")


# =====================================================================
# 7. routed-weights.svg
# =====================================================================
svg = canvas(
    316,
    "Routed expert: interleaving gate and up columns into one matrix multiply",
    "Putting (G_c, U_c) in adjacent columns lets a single 128-column tile feed 64 SwiGLU pairs in LDS",
)
# Top matmul diagram
label(96, 76, "Input X", INK, 11.5, True)
label(372, 76, "Weights  [5120, 1152]", INK, 11.5, True)
label(730, 76, "Output  [R, 1152]", INK, 11.5, True)
card(24, 92, 144, 58, "Selected rows", "[R, 5120]  MXFP8", INK, PALE, BORDER, 12)
label(194, 126, "×", INK, 18, True)
card(222, 86, 146, 70, "Gate weights", "[5120, 576]  MXFP4", SHARED, MINT, SHARED_BD, 12)
card(376, 86, 146, 70, "Up weights", "[5120, 576]  MXFP4", ROUTED, SKY, ROUTED_BD, 12)
label(550, 126, "=", INK, 18, True)
card(580, 92, 144, 58, "Gate out", "[R, 576]", SHARED, MINT, SHARED_BD, 12)
card(732, 92, 144, 58, "Up out", "[R, 576]", ROUTED, SKY, ROUTED_BD, 12)

# Bottom column layout comparison
for interleaved, title, columns, y in [
    (False, "Concatenated", [0, 1, None, 574, 575, 576, 577, None, 1150, 1151], 186),
    (True, "Interleaved", [0, 1, 2, 3, None, None, 1148, 1149, 1150, 1151], 254),
]:
    label(88, y + 18, title, SHARED if interleaved else INK, 11.5, True)
    label(88, y + 40, "col index", MUTED, 10)
    for j, col in enumerate(columns):
        x = 164 + 71 * j
        if col is None:
            if columns[j - 1] is not None:
                label(x + (64 if columns[j + 1] is None else 32), y + 20, "...", MUTED, 13, True)
            continue
        part, ch = (col % 2, col // 2) if interleaved else divmod(col, 576)
        fg, fill, bd, letter = (SHARED, MINT, SHARED_BD, "G") if part == 0 else (ROUTED, SKY, ROUTED_BD, "U")
        box(x, y, 64, 30, fill, bd, sw=1.1, rx=4)
        label(x + 32, y + 20, f"{letter}{ch}", fg, 11.5, True)
        label(x + 32, y + 44, str(col), MUTED, 9.5)
save("routed-weights.svg")


# =====================================================================
# 8. routed-gate-up.svg
# =====================================================================
svg = canvas(
    414,
    "Routed gate/up: 128-column task tiling and 4 wave pairs",
    "Example expert receives R = 7 tokens -> 2 rows x 9 tiles = 18 tasks.  Each wave pair splits K = 5120 in half.",
)
label(76, 86, "Rows 0-5", BODY, 11, True)
label(76, 128, "Row 6", BODY, 11, True)
for j in range(9):
    x = 136 + 82 * j
    label(x + 38, 70, f"{128 * j}-{128 * j + 127}", MUTED, 9.5, True)
    box(x, 78, 76, 36, ROUTED if j == 0 else SKY, ROUTED if j == 0 else ROUTED_BD, sw=1.1, rx=4)
    box(x, 120, 76, 22, SKY, ROUTED_BD, sw=1.0, rx=4)
label(174, 100, "6 x 128", WHITE, 11, True)
label(174, 135, "1 x 128", ROUTED, 9.5, True)

# Divider to zoomed-in workgroup
draw("line", x1=24, y1=160, x2=876, y2=160, stroke=HAIRLINE, stroke_width=1)
pill(296, 170, 308, 24, "Zoom: 1 workgroup = 128 cols (64 gate/up pairs)", SKY, ROUTED, ROUTED_BD, 11)

label(76, 222, "Cols", BODY, 11, True)
label(76, 256, "K: 0-2559", MUTED, 10.5, True)
label(76, 300, "K: 2560-5119", MUTED, 10.5, True)
label(76, 362, "LDS", SHARED, 11, True)
label(76, 377, "reduction", MUTED, 10)

for j, wave in enumerate((0, 1, 4, 5)):
    x = 136 + 186 * j
    label(x + 89, 222, f"{32 * j}-{32 * j + 31}", ROUTED, 11, True)
    for half in range(2):
        y = 234 + 44 * half
        box(x, y, 178, 36, SKY, ROUTED_BD, sw=1.1, rx=5)
        label(x + 89, y + 22, f"Wave {wave + 2 * half}", ROUTED, 11.5, True)
    arrow(x + 89, 314, x + 89, 338, ROUTED, sw=1.4)
    card(x, 340, 178, 52, f"Wave {wave} + Wave {wave + 2}", f"6 x 32  |  pairs {16 * j}-{16 * j + 15}", INK, PALE, BORDER, 11.5)
save("routed-gate-up.svg")


# =====================================================================
# 9. routed-mfma.svg
# =====================================================================
svg = canvas(
    302,
    "Wave 0: two 16x16x32 FP8 MFMAs share one 32-element K-slice",
    "Each MFMA computes 8 interleaved (gate, up) pairs; activations and scales are read from LDS only once",
)
box(116, 68, 668, 38, PALE, BORDER, sw=1.2)
label(450, 91, "Same activation slice for both MFMAs:   [6, 32]  padded to  [16, 32]  (token 5 repeated)", INK, 11.5, True)

for h in range(2):
    x = 24 + 436 * h
    mid = x + 208
    arrow(mid, 106, mid, 128, BODY)
    label(mid, 144, f"MFMA {h}   |   Weight cols {16 * h}-{16 * h + 15}", INK, 11.5, True)
    for i in range(8):
        left = x + 52 * i
        label(left + 24, 164, str(8 * h + i), MUTED, 10.5, True)
        for j, (letter, fg, fill, bd) in enumerate([
            ("G", SHARED, MINT, SHARED_BD),
            ("U", ROUTED, SKY, ROUTED_BD),
        ]):
            pos = left + 24 * j
            box(pos, 172, 22, 34, fill, bd, sw=1.0, rx=3)
            label(pos + 11, 193, letter, fg, 11, True)
    arrow(mid, 208, mid, 228, BODY)
    card(x, 228, 416, 52, "[16, 32] x [32, 16]  ->  [16, 16] partial sum",
         f"Interleaved pairs {8 * h}-{8 * h + 7}  (FP32 FMA applies scales)", INK, PALE, BORDER, 11.5)
save("routed-mfma.svg")


# =====================================================================
# 10. down-columns.svg
# =====================================================================
svg = canvas(
    336,
    "Down projection: 320 tasks split along the 5120 output columns",
    "Assigning all active experts' same 16 columns to one workgroup lets top-6 reduction happen inside LDS",
)
# Highlight Task 0 column
box(428, 66, 124, 250, SAND, ROUTER_BD, sw=1.2, rx=6)
label(184, 88, "MXFP8 in HBM", MUTED, 11, True)
label(322, 88, "Down weight", MUTED, 11, True)
for j, x in [(0, 490), (1, 628), (319, 804)]:
    fg = ROUTER if j == 0 else INK
    label(x, 82, f"Task {j}", fg, 11.5, True)
    label(x, 97, f"cols {16 * j}-{16 * j + 15}", MUTED, 9.5)

for y, name, rows, fg, fill, bd in [
    (106, "Shared", "M", SHARED, MINT, SHARED_BD),
    (150, "Routed A", "7", ROUTED, SKY, ROUTED_BD),
    (194, "Routed B", "2", ROUTED, SKY, ROUTED_BD),
]:
    label(70, y + 22, name, fg, 11.5, True)
    for x, w, txt in [(184, 112, f"[{rows}, 576]"), (322, 112, "[576, 5120]")]:
        box(x - w / 2, y, w, 34, fill, bd, sw=1.0, rx=5)
        label(x, y + 21, txt, fg, 11.5, True)
    label(253, y + 21, "×", MUTED, 13, True)
    arrow(382, y + 17, 420, y + 17, BODY, sw=1.3)
    for x in (490, 628, 804):
        box(x - 52, y, 104, 34, fill, bd, sw=1.0, rx=5)
        label(x, y + 21, f"[{rows}, 16]", fg, 11.5, True)
    label(716, y + 21, "...", MUTED, 14, True)

label(184, 244, "...", MUTED, 13, True)
label(322, 244, "...", MUTED, 13, True)
label(184, 278, "Combined output per task", INK, 11.5, True)
label(184, 294, "M rows total, written in 6-row batches", MUTED, 10.5)
arrow(334, 283, 420, 283, BODY, sw=1.3)
for x in (490, 628, 804):
    arrow(x, 234, x, 264, ROUTER if x == 490 else BODY, sw=1.3)
    box(x - 52, 266, 104, 34, PALE, BORDER, sw=1.1, rx=5)
    label(x, 287, "[M, 16]", INK, 11.5, True)
label(716, 287, "...", MUTED, 14, True)
save("down-columns.svg")


# =====================================================================
# 11. down-combine.svg
# =====================================================================
svg = canvas(
    338,
    "Token 4 combine: fixed top-6 order in LDS before TP4 All-Reduce",
    "Because every addition rounds to BF16, waves write separate slots; one barrier precedes ordered summation",
)
label(246, 78, "Weighted routed results in LDS", ROUTED, 11.5, True)
label(246, 94, "[6M, 16] per slot  (2 B/elem)", MUTED, 10)
label(568, 78, "Shared in LDS", SHARED, 11.5, True)
label(568, 94, "[M, 16] per slot", MUTED, 10)
label(780, 78, "Temp LDS", INK, 11.5, True)
label(780, 94, "up to 6 x 16", MUTED, 10)

for k in range(6):
    x = 24 + k * 75
    box(x, 106, 68, 40, SKY, ROUTED_BD, sw=1.1, rx=5)
    label(x + 34, 130, f"Pick {k}", ROUTED, 11, True)
label(246, 164, "Sum left -> right in fixed top-6 order", ROUTED, 10.5, True)

label(494, 131, "+", INK, 16, True)
box(514, 106, 108, 40, MINT, SHARED_BD, sw=1.1, rx=5)
label(568, 130, "Shared", SHARED, 11.5, True)

arrow(628, 126, 684, 126, BODY)
box(684, 106, 192, 40, PALE, BORDER, sw=1.2, rx=5)
label(780, 130, "Rank partial sum (BF16)", INK, 11.5, True)

arrow(780, 146, 780, 196, BODY)
box(24, 196, 852, 118, PALE, BORDER, sw=1.2, rx=7)
label(450, 222, "Broadcast the same 16 BF16 values to all 4 peer buffers in HBM", INK, 12, True)
for rank in range(4):
    x = 42 + rank * 208
    card(x, 236, 192, 60, f"Rank {rank} peer buffer", "16 BF16 values (packed)", INK, WHITE, BORDER, 11.5)
save("down-combine.svg")


# =====================================================================
# 12. shared-two-passes.svg
# =====================================================================
svg = canvas(
    338,
    "M48 two-pass shared execution: LDS reuse without grid barrier",
    "shared0 = 288 -> Task 0/256 run on WG 32, Task 1/257 on WG 33; HBM rows do not overlap",
)
for y, name, sub, fg in [
    (96, "Workgroup A", "(WG 32)", SHARED),
    (190, "HBM Mailbox", "(round tag)", ROUTER),
    (282, "Workgroup B", "(WG 33)", ROUTED),
]:
    label(86, y, name, fg, 12.5, True)
    label(86, y + 16, sub, MUTED, 11)

for x, task in [(164, 0), (582, 256)]:
    row, col = divmod(task, 36)
    row, col = row * 6, col * 16
    mid = x + 146
    card(x, 76, 292, 52, f"Task {task}   |   Cols {col}-{col + 15}", "Computes left half of pair", SHARED, MINT, SHARED_BD, 12.5)
    arrow(mid, 128, mid, 170, SHARED)
    label(mid + 36, 154, "Write", SHARED, 11.5, True)
    card(x, 170, 292, 52, f"Rows {row}-{row + 5}   |   Cols {col}-{col + 15}", "Disjoint HBM addresses", ROUTER, SAND, ROUTER_BD, 12.5)
    arrow(mid, 222, mid, 260, ROUTED)
    label(mid + 36, 246, "Read", ROUTED, 11.5, True)
    card(x, 260, 292, 52, f"Task {task + 1}   |   Cols {col + 16}-{col + 31}",
         f"Quantizes cols {col}-{col + 31}", ROUTED, SKY, ROUTED_BD, 12.5)

for y, col in [(102, SHARED), (286, ROUTED)]:
    arrow(456, y, 582, y, col)
    label(519, y - 10, "Reuse LDS", col, 11.5, True)
save("shared-two-passes.svg")


# =====================================================================
# 13. ffn-seam-dataflow.svg
# =====================================================================
svg = canvas(
    442,
    "K2 FFN seam: 160 column tasks feed two independent sets of row tasks",
    "M tokens per rank. Each column task updates all M tokens. Each row task handles one token.",
)
card(32, 70, 394, 51, "Four residual streams", "[M, 4, 5120]", INK, PALE, BORDER, 14)
card(474, 70, 394, 51, "Attention output after All-Reduce", "[M, 5120]", INK, PALE, BORDER, 14)
for x in (229, 671):
    arrow(x, 121, x, 142)

# A column task handles the same slice of all four residual streams.
box(32, 142, 836, 113, WHITE, BORDER)
label(450, 166, "Update four residual streams    |    5120 / 32 = 160 tasks", INK, 15, True)
for i, (x, cols) in enumerate([(54, "0-31"), (261, "32-63"), (639, "5088-5119")]):
    for stream in range(4):
        draw("rect", x=x, y=181 + stream * 9, width=207, height=8,
             fill=INK if i == 0 else BORDER, rx=1)
    label(x + 103.5, 237, f"Columns {cols}", BODY, 12, True)
label(553, 202, "...", MUTED, 20, True)
for x, fg, fill, bd, part, task, output in [
    (32, ROUTED, SKY, ROUTED_BD, "24 projection partial sums + 1 sum of squares",
     "Compute new coefficients", "[M, 24]   for the next layer"),
    (474, SHARED, MINT, SHARED_BD, "32 values after mixing with the 4 weights from K1",
     "RMSNorm", "[M, 5120]   input to MoE"),
]:
    cx = x + 197
    arrow(cx, 255, cx, 281, fg)
    label(cx, 299, "From each of the 160 tasks, per token", MUTED, 12)
    label(cx, 319, part, fg, 13, True)
    arrow(cx, 329, cx, 349, fg)
    box(x, 349, 394, 72, fill, bd)
    label(cx, 378, f"{task}    |    M tasks", fg, 15, True)
    label(cx, 402, output, BODY, 14)
save("ffn-seam-dataflow.svg")


# =====================================================================
# 14. seam-grid-wrap.svg
# =====================================================================
svg = canvas(
    350,
    "Seam task wrap-around at M96  (160 + 2M = 352 tasks)",
    "Read down a column to see both tasks assigned to the same workgroup. Each group runs its own tasks in order.",
)


def strip_label(x, y, text, color):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        label(x, y + 4 + 15 * (i - (len(lines) - 1) / 2), line, color, 11, True)


def draw_wg_strip(y, title, sub, grid_n, segs_p1, segs_p2, limit_txt, ok=True):
    x0, total_w = 212, 660
    scale = total_w / 304.0
    label(26, y + 26, title, INK, 12.5, True, anchor="start")
    label(26, y + 44, sub, MUTED, 10.5, anchor="start")
    for tick in [0, 48, 96, 160, 256, 304]:
        if tick > grid_n:
            continue
        tx = x0 + tick * scale
        draw("line", x1=tx, y1=y - 4, x2=tx, y2=y + 84, stroke=HAIRLINE, stroke_width=1, stroke_dasharray="3 3")
        label(tx, y - 9, str(tick), MUTED, 10)
    gw = grid_n * scale
    box(x0, y, gw, 36, PALE, BORDER, sw=1.0, rx=4)
    label(x0 - 12, y + 22, "Pass 1", MUTED, 10.5, True, anchor="end")
    for a, b, txt, fill, fg, bd in segs_p1:
        sx, sw = x0 + a * scale, (b - a) * scale
        box(sx, y, sw, 36, fill, bd, sw=1.1, rx=4)
        strip_label(sx + sw / 2, y + 18, txt, fg)
    box(x0, y + 44, gw, 34, WHITE, BORDER, sw=1.0, rx=4, dash="4 3")
    label(x0 - 12, y + 65, "Pass 2", MUTED, 10.5, True, anchor="end")
    for a, b, txt, fill, fg, bd in segs_p2:
        sx, sw = x0 + a * scale, (b - a) * scale
        box(sx, y + 44, sw, 34, fill, bd, sw=1.1, rx=4)
        strip_label(sx + sw / 2, y + 61, txt, fg)
    if grid_n < 304:
        ux = x0 + gw + 8
        uw = (304 - grid_n) * scale - 8
        box(ux, y, uw, 78, PALE, BORDER, sw=1.0, rx=4, dash="3 3")
        label(ux + uw / 2, y + 36, "no WGs", MUTED, 10)
        label(ux + uw / 2, y + 51, "(grid=256)", MUTED, 9.5)
    label(x0 + total_w / 2, y + 98, limit_txt, SHARED if ok else DANGER, 11, True)


draw_wg_strip(
    90, "K1 (256 WGs)", "Attn seam", 256,
    [(0, 160, "Update residuals  0..159", PALE, INK, BORDER),
     (160, 256, "RMSNorm  160..255", MINT, SHARED, SHARED_BD)],
    [(0, 96, "Coeffs  256..351 -> WG 0..95", SKY, ROUTED, ROUTED_BD)],
    "K1 stays at 256 WGs so 512 Q-proj tasks divide evenly (2/WG).  Cap: 160 + 2M ≤ 256 + 96 = 352 (M96 exact).",
)
draw_wg_strip(
    224, "K2 (304 WGs)", "FFN seam", 304,
    [(0, 160, "Update residuals  0..159", PALE, INK, BORDER),
     (160, 256, "Coeffs  160..255", SKY, ROUTED, ROUTED_BD),
     (256, 304, "RMSNorm\n256..303", MINT, SHARED, SHARED_BD)],
    [(0, 48, "RMSNorm\n304..351", MINT, SHARED, SHARED_BD)],
    "K2 moves 256 -> 304 WGs at M81 (160 + 2×81 = 322 > 320).  Cap: 160 + 2M ≤ 304 + 64 = 368 (M96 passes).",
)
save("seam-grid-wrap.svg")


# =====================================================================
# 15. peer-buffers.svg  (upgraded alternating dual-buffer timeline!)
# =====================================================================
svg = canvas(
    264,
    "Alternating peer buffers prevent overwriting unread partial sums",
    "One legal ordering across two TP4 ranks: even rounds use Buffer A, odd rounds use Buffer B",
)
for x, title, fg in [(252, "Round e (even)", ROUTED), (508, "Round e + 1 (odd)", SHARED), (764, "Round e + 2 (even)", ROUTED)]:
    label(x, 78, title, fg, 12, True)
    draw("line", x1=x - 118, y1=86, x2=x + 118, y2=86, stroke=HAIRLINE, stroke_width=1)

for y, rank in [(126, "Rank 0"), (214, "Rank 1")]:
    label(76, y, rank, INK, 12.5, True)

card(134, 96, 236, 54, "Buffer A", "Read complete (fast rank)", ROUTED, SKY, ROUTED_BD, 12)
card(390, 96, 236, 54, "Buffer B", "Wait for Rank 1 to publish", SHARED, MINT, SHARED_BD, 12)
card(646, 96, 236, 54, "Reuse Buffer A", "Safe after round e + 1 completes", ROUTED, SKY, ROUTED_BD, 12)
arrow(370, 123, 390, 123, BODY)
arrow(626, 123, 646, 123, BODY)

card(134, 184, 236, 54, "Buffer A", "Still reading A (slow rank)", ROUTED, SKY, ROUTED_BD, 12)
card(390, 184, 236, 54, "Buffer B", "Write partial sum + release", SHARED, MINT, SHARED_BD, 12)
arrow(370, 211, 390, 211, BODY)

arrow(508, 184, 508, 150, ROUTER, dashed=True, sw=1.5)
pill(522, 157, 118, 19, "partial sum ready", SAND, ROUTER, ROUTER_BD, 9.5)
label(450, 252, "Because Rank 1 must finish reading A before writing B, Rank 0 cannot reach round e + 2 and overwrite A prematurely.",
      MUTED, 10.5)
save("peer-buffers.svg")


# =====================================================================
# 16. moe-dataflow-lds.svg
# =====================================================================
svg = canvas(
    914,
    "M96 MoE   |   Two activation quantizations on one TP4 rank",
    "Read down each expert path for tensor shapes. The timeline below shows how one workgroup reuses LDS.",
)


def draw_moe_overview():
    members = {m["name"]: m["size_bytes"] for m in layout_model(96)["MoE_members"]}

    def step(x, y, w, title, line, detail, dashed=False):
        box(x, y, w, 74, WHITE, BORDER, sw=1.2, dash="5 3" if dashed else None)
        cx = x + w / 2
        label(cx, y + 21, title, INK, 14.5, True)
        label(cx, y + 42, line, BODY, 13)
        label(cx, y + 61, detail, MUTED, 12.5)

    card(24, 70, 852, 36, "FFN seam output X   |   BF16 [96, 5120] in global memory", None, INK, PALE, BORDER, 14)
    for x in (297, 732):
        arrow(x, 106, x, 126)
    step(24, 126, 546, "1. Quantize X for gate/up",
         "Two MXFP8 copies in global memory, one per path",
         "Each copy: FP8 [96, 5120]  +  160 scales per token")
    step(588, 126, 288, "Router reads BF16 X",
         "Top 6 of 384 experts per token", "96 x 6 = 576 expert selections")
    for x in (232, 526, 732):
        arrow(x, 200, x, 224)

    step(24, 224, 416, "Shared expert   |   Gate, then up",
         "Read X in batches of 6 tokens via LDS",
         "SwiGLU: 96 tokens x 576 channels")
    step(460, 224, 416, "Routed experts   |   Interleaved gate/up",
         "Gather up to 6 rows of X per expert tile via LDS",
         "SwiGLU: (96 x 6) selections x (2304 / 4) channels")
    for x in (232, 668):
        arrow(x, 298, x, 320)
        arrow(x, 394, x, 416)
        arrow(x, 490, x, 512)
    for x, rows, how in [(24, 96, "Pair adjacent 16-column tiles"),
                         (460, 576, "Quantize two groups within a 64-column tile")]:
        step(x, 320, 416, "2. Quantize SwiGLU for down", how,
             f"Global memory: FP8 [{rows}, 576]  +  18 scales per row", dashed=True)
    step(24, 416, 416, "Shared down   |   16 output columns",
         "Load 6 rows and their scales into LDS",
         "LDS per task: BF16 [96, 16]")
    step(460, 416, 416, "Routed down   |   Same 16 columns",
         "Load activations and scales directly into VGPRs",
         "LDS per task: weighted BF16 [576, 16]")
    card(24, 512, 852, 52, "Combine 6 routed results and 1 shared result per token in a fixed order",
         "One task produces [96, 16]. Together, 320 tasks cover [96, 5120] for the TP4 All-Reduce.",
         INK, PALE, BORDER, 14, BODY)

    draw("line", x1=24, y1=583, x2=876, y2=583, stroke=HAIRLINE, stroke_width=1)
    label(450, 608, "LDS per workgroup   |   Read each row from left to right", INK, 16, True)
    label(450, 629, "Each row reserves its largest entry. Different rows occupy separate addresses.", MUTED, 12.5)
    start, pitch = 191, 138
    for i, name in enumerate(["Router", "Shared gate/up", "Build route table", "Routed gate/up", "Down + combine"]):
        label(start + i * pitch + 66, 655, name, BODY, 12, True)

    def region(y, key, title, palette, cells):
        fill, fg, stroke = palette
        size = members[key]
        assert max(n for _, _, _, n in cells) == size
        label(101, y + 17, title, fg, 13, True)
        label(101, y + 34, f"{key}   |   {size:,} B", MUTED, 12)
        for col, span, use, count in cells:
            x, w = start + col * pitch, span * pitch - 6
            box(x, y, w, 43, fill, stroke, sw=1.1, rx=5)
            label(x + w / 2, y + 17, use, fg, 12, True)
            label(x + w / 2, y + 34, f"{count:,} B", BODY, 12)

    region(666, "red", "Reduction", (SKY, ROUTED, ROUTED_BD),
           [(0, 1, "Router", 8192), (1, 1, "Gate, then up", 8192), (2, 1, "Scratch", 6400),
            (3, 1, "Gate and up", 6144), (4, 1, "Shared down", 8192)])
    region(716, "stage", "Inputs and slots", (MINT, SHARED, SHARED_BD),
           [(1, 1, "Shared X", 34752), (3, 1, "Routed X", 34752), (4, 1, "Input + 2 slots", 47136)])
    region(766, "pair", "Temporary tile", (PALE, INK, BORDER),
           [(1, 1, "SwiGLU", 384), (4, 1, "Combine", 384)])
    region(816, "tab", "Route table", (SAND, ROUTER, ROUTER_BD),
           [(2, 1, "Write", 9808), (3, 2, "Read the same table", 9808)])
    assert sum(members.values()) + 8 == 65536
    label(450, 889, "8,192  +  47,136  +  384  +  9,808  +  16 (timestamp slot and alignment)  =  65,536 B",
          INK, 13.5, True)


draw_moe_overview()
save("moe-dataflow-lds.svg")


# =====================================================================
# 17. mfma-lanes.svg
# =====================================================================
svg = canvas(
    326,
    "One 16 × 16 MFMA output tile: lane IDs and kept token columns",
    "Each lane holds 4 consecutive rows of one token column; only cols 0-5 (24 of 64 lanes) hold valid tokens",
)
label(506, 76, "Token column index", MUTED, 11, True)
label(76, 94, "Weight rows", MUTED, 10.5, True)
for col in range(16):
    x = 136 + col * 46
    keep = col < 6
    fg, fill, bd = (SHARED, MINT, SHARED_BD) if keep else (MUTED, PALE, HAIRLINE)
    label(x + 21, 94, str(col), fg, 10.5, keep)
    for row in range(4):
        y = 104 + row * 40
        if col == 0:
            label(76, y + 23, f"{4 * row}-{4 * row + 3}", BODY, 10.5)
        box(x, y, 42, 36, fill, bd, sw=1.0, rx=4)
        label(x + 21, y + 22, str(16 * row + col), fg, 11.5, keep)

box(136, 274, 272, 36, MINT, SHARED_BD, sw=1.2, rx=5)
label(272, 296, "Store 24 lanes × 4 FP32 = 96 values", SHARED, 11, True)
box(416, 274, 452, 36, PALE, BORDER, sw=1.1, rx=5)
label(642, 296, "Skip 40 padding lanes  (saves 10,240 B across 8 waves × 2 tiles)", BODY, 11, True)
save("mfma-lanes.svg")


# =====================================================================
# 18. lds-m96-budget.svg
# =====================================================================
svg = canvas(
    364,
    "M96 LDS usage per workgroup vs 64 KiB (65,536 B) CU limit",
    "All horizontal bars share the exact same byte scale; dashed vertical line marks 65,536 B",
)
x0, max_bytes, bar_w = 200, 94000.0, 594.0


def bscale(b):
    return b / max_bytes * bar_w


def draw_lds_bar(y, title, sub, segs, total_b, overflow_b=0):
    label(98, y + 17, title, INK, 12.5, True)
    label(98, y + 33, sub, MUTED, 11)
    cx = x0
    for val, txt, fill, fg, bd in segs:
        sw = bscale(val)
        box(cx, y, sw, 38, fill, bd, sw=1.0 if sw >= 4 else 0.7, rx=3 if sw >= 8 else 0)
        if txt:
            if sw >= 72:
                label(cx + sw / 2, y + 16, txt, fg, 11, True)
                label(cx + sw / 2, y + 31, f"{val:,}", MUTED, 11)
            elif sw >= 40:
                label(cx + sw / 2, y + 23, txt, fg, 11, True)
        cx += sw
    if overflow_b > 0:
        label(cx + 8, y + 16, f"{total_b:,} B", DANGER, 11.5, True, anchor="start")
        label(cx + 8, y + 31, f"+{overflow_b:,} B", DANGER, 11, True, anchor="start")
    else:
        label(cx + 8, y + 23, f"{total_b:,} B (exact)", SHARED, 11.5, True, anchor="start")


label(450, 74, "FFN seam  (one workgroup updates 32 cols for all 96 tokens)", BODY, 12, True)
draw_lds_bar(
    86, "Stock FP32 residual", "M96 overflows",
    [(16384, "partial", SKY, ROUTED, ROUTED_BD),
     (49152, "residual (FP32: 512 B/row)", DANGER_BG, DANGER, DANGER_BD),
     (12288, "weights", SAND, ROUTER, ROUTER_BD),
     (12288, "attn out", PALE, INK, BORDER)],
    90112, 24576,
)
draw_lds_bar(
    136, "M > 48 BF16 residual", "Saves 24,576 B",
    [(16384, "partial", SKY, ROUTED, ROUTED_BD),
     (24576, "residual (BF16)", MINT, SHARED, SHARED_BD),
     (12288, "weights", SAND, ROUTER, ROUTER_BD),
     (12288, "attn out", PALE, INK, BORDER)],
    65536, 0,
)

label(450, 206, "MoE  (M96, 2 down task slots, reduction = 8,192 B)", BODY, 12.5, True)
draw_lds_bar(
    218, "Uncompacted tab", "32-bit route table",
    [(8192, "red", SKY, ROUTED, ROUTED_BD),
     (17296, "tab (17,296)", DANGER_BG, DANGER, DANGER_BD),
     (384, "", PALE, INK, BORDER),
     (47136, "stage (47,136 B)", MINT, SHARED, SHARED_BD),
     (16, "", PALE, INK, BORDER)],
    73024, 7488,
)
draw_lds_bar(
    268, "SDL304 compact tab", "Saves 7,488 B",
    [(8192, "red", SKY, ROUTED, ROUTED_BD),
     (9808, "tab", SAND, ROUTER, ROUTER_BD),
     (384, "", PALE, INK, BORDER),
     (47136, "stage (in + 2 down slots)", MINT, SHARED, SHARED_BD),
     (16, "", PALE, INK, BORDER)],
    65536, 0,
)

lx = x0 + bscale(65536)
draw("line", x1=lx, y1=78, x2=lx, y2=318, stroke=DANGER, stroke_width=2, stroke_dasharray="5 3")
label(lx, 333, "65,536 B (64 KiB CU limit)", DANGER, 11.5, True)
label(x0, 333, "0 B", MUTED, 11)
label(450, 353, "SDL304 MoE: red [0..8,192) | tab [8,192..18,000) | pair 384 B | stage [18,384..65,520) | tls+pad 16 B",
      MUTED, 11)
save("lds-m96-budget.svg")


# =====================================================================
# 19. route-pick-order.svg
# =====================================================================
def route_pick_order():
    # Show the beginning of the order array, grouped by expert and then token.
    picks = [(3, 0, 0), (3, 2, 0), (7, 1, 0), (7, 4, 2), (7, 6, 1)]
    focus = picks.index((7, 4, 2))
    assert sorted(picks) == picks and focus == 3
    x0, pitch = 176, 138
    for i, (expert, token, choice) in enumerate(picks):
        x = x0 + pitch * i
        pick_id = 6 * token + choice
        highlight = i == focus
        fg, bg, edge = (ROUTER, SAND, ROUTER_BD) if highlight else (INK, WHITE, HAIRLINE)
        if i == 0 or picks[i - 1][0] != expert:
            count = sum(e == expert for e, _, _ in picks)
            color, fill, stroke = (ROUTED, SKY, ROUTED_BD) if expert == 7 else (BODY, PALE, BORDER)
            card(x, 72, pitch * count - 6, 32, f"Expert {expert}", color=color, fill=fill, stroke=stroke)
        box(x, 111, pitch - 6, 99, bg, edge, sw=1.2)
        cx = x + (pitch - 6) / 2
        label(cx, 133, f"{i}", fg, 14, True)
        label(cx, 166, f"#{pick_id}", fg, 17, True)
        label(cx, 196, f"({token}, {choice})", fg, 13, highlight)
    for y, name in [(92, "Sorted by expert"), (133, "Activation row"), (166, "Stored pick ID"), (196, "(Token, choice)")]:
        label(24, y, name, BODY, 13, True, "start")
    label(875, 164, "...", MUTED, 14, True)
    mid = x0 + focus * pitch + (pitch - 6) / 2
    arrow(mid, 210, mid, 237, ROUTER)
    label(mid - 18, 227, "Pick #26 maps to row 3", ROUTER, 12, True, "end")
    card(24, 238, 249, 60, "Gate/up for expert 7", "Read quantized X for token 4", ROUTED, SKY, ROUTED_BD)
    card(301, 238, 264, 60, "SwiGLU output in memory", "Write and read quantized row 3", INK, PALE, BORDER)
    card(593, 238, 283, 60, "Down for expert 7", "Use routing weight (4, 2) and store in LDS", ROUTED, SKY, ROUTED_BD)
    arrow(273, 268, 301, 268, ROUTED)
    arrow(565, 268, 593, 268, ROUTED)


svg = canvas(
    318, "From token order to expert order and back",
    "Token 4 selects expert 7 at choice 2. Its pick ID is 4 × 6 + 2 = 26. All indices start at zero.",
)
route_pick_order()
save("route-pick-order.svg")


# =====================================================================
# 20. route-lds-budget.svg
# =====================================================================
def route_lds_budget():
    members = {m["name"]: m["size_bytes"] for m in layout_model(96)["MoE_members"]}
    capacity = members["red"]
    prefix, masks, slots = 64 * 4, 384 * 3 * 4, 384 * 4
    used = prefix + masks + slots
    assert used == 6400 < capacity == 8192
    label(24, 81, "1    Reduction buffer during the build", INK, 14, True, "start")
    label(876, 81, f"{used:,} B used out of {capacity:,} B", ROUTED, 13, True, "end")
    start, width = 123, 753
    label(64, 112, "Prefix sums", BODY, 12, True)
    label(64, 130, f"{prefix} B", MUTED, 12)
    arrow(106, 119, start, 119, MUTED)
    offset = 0
    for n, name, fg, fill, edge in [
        (prefix, "", INK, PALE, BORDER),
        (masks, "Token bitmaps for 384 experts", ROUTED, SKY, ROUTED_BD),
        (slots, "Expert ID to slot", ROUTER, SAND, ROUTER_BD),
        (capacity - used, "Unused", MUTED, WHITE, HAIRLINE),
    ]:
        left = start + width * offset / capacity
        extent = width * n / capacity
        box(left, 94, extent, 50, fill, edge, sw=1.1, rx=3)
        if name:
            label(left + extent / 2, 114, name, fg, 13, True)
            label(left + extent / 2, 133, f"{n:,} B", BODY, 12.5)
        offset += n
    assert offset == capacity
    arrow(450, 144, 450, 176, ROUTED)
    label(466, 164, "Workgroup barrier", MUTED, 12, False, "start")
    card(123, 177, 753, 35, "Same addresses reused for routed gate/up (6,144 B), then shared down (8,192 B)",
         color=ROUTED, fill=SKY, stroke=ROUTED_BD, tsize=12.5)
    draw("line", x1=24, y1=230, x2=876, y2=230, stroke=HAIRLINE, stroke_width=1)
    label(24, 256, "2    Route table kept through down", INK, 14, True, "start")
    counts = (576, 385, 385, 480)
    packed = sum((n + 1) // 2 for n in counts)
    saved = (slots, 576 * 4, (sum(counts) - packed) * 4)
    after = members["tab"]
    before = after + sum(saved)
    assert before == 17296 and after == 9808
    label(876, 256, f"{before:,} B to {after:,} B", SHARED, 13, True, "end")
    for i, (name, n, fg, fill, edge) in enumerate([
        ("Move the expert-to-slot map", saved[0], ROUTER, SAND, ROUTER_BD),
        ("Drop the pick-to-slot map", saved[1], INK, PALE, BORDER),
        ("Pack four index arrays", saved[2], SHARED, MINT, SHARED_BD),
    ]):
        x = 24 + 300 * i
        box(x, 270, 252, 57, fill, edge, sw=1.2)
        label(x + 126, 292, name, fg, 13, True)
        label(x + 126, 314, f"{n:,} B", fg, 14, True)
        if i:
            label(x - 24, 305, "+", BODY, 19, True)
    label(450, 354, f"Total saved in the route table = {sum(saved):,} B", SHARED, 14, True)


svg = canvas(
    374, "M96 routing in LDS per workgroup",
    "The bitmaps already use the reduction buffer. Only the expert-to-slot map moves out of the route table at M81.",
)
route_lds_budget()
save("route-lds-budget.svg")


# =====================================================================
# 21. m-limit-dashboard.svg  (data from inspect-resources.py)
# =====================================================================
svg = canvas(
    364,
    "Scaling constraints from M40 to M98  (computed by inspect-resources.py)",
    "Left: LDS usage vs 64 KiB hardware cap.  Right: task count normalized to each stage's allowed capacity.",
)
ms = list(range(40, 99))
recs = [layout_model(m) for m in ms]

# Left panel: LDS bytes
px, py, pw, ph = 64, 82, 376, 214
box(px, py, pw, ph, WHITE, BORDER, sw=1.0, rx=4)
label(px + pw / 2, py - 9, "LDS usage per workgroup (KiB)", INK, 12, True)
y_min, y_max = 44000.0, 68000.0


def lx_map(m):
    return px + (m - 40) / 58.0 * pw


def ly_map(b):
    return py + ph - (b - y_min) / (y_max - y_min) * ph


for b_val in [48, 52, 56, 60, 64]:
    gy = ly_map(b_val * 1024)
    is_cap = b_val == 64
    draw("line", x1=px, y1=gy, x2=px + pw, y2=gy,
         stroke=DANGER if is_cap else HAIRLINE, stroke_width=1.6 if is_cap else 1,
         stroke_dasharray="5 3" if is_cap else "none")
    label(px - 22, gy + 4, f"{b_val}K", DANGER if is_cap else MUTED, 10, is_cap)

for mt in [42, 49, 65, 81, 96]:
    gx = lx_map(mt)
    draw("line", x1=gx, y1=py, x2=gx, y2=py + ph, stroke="#f1f5f9", stroke_width=1)
    label(gx, py + ph + 14, str(mt), INK if mt in (42, 96) else MUTED, 10, mt in (42, 96))

draw("polyline", fill="none", stroke=ROUTED, stroke_width=2.1,
     points=" ".join(f"{lx_map(r['M']):.1f},{ly_map(r['K2_seam_bytes']):.1f}" for r in recs))
draw("polyline", fill="none", stroke=SHARED, stroke_width=2.1,
     points=" ".join(f"{lx_map(r['M']):.1f},{ly_map(r['MoE_bytes']):.1f}" for r in recs))

for r in recs:
    if r["M"] in (96, 97):
        col = SHARED if r["M"] == 96 else DANGER
        draw("circle", cx=f"{lx_map(r['M']):.1f}", cy=f"{ly_map(r['MoE_bytes']):.1f}", r=3.6, fill=col)
        draw("circle", cx=f"{lx_map(r['M']):.1f}", cy=f"{ly_map(r['K2_seam_bytes']):.1f}", r=3.6, fill=col)

label(lx_map(55), ly_map(46400), "BF16 res.", ROUTED, 11, True)
label(lx_map(70), ly_map(61800), "6-col red", SHARED, 11, True)
label(lx_map(87), ly_map(55000), "Int16 tab", SHARED, 11, True)

# Left legend
draw("line", x1=px + 12, y1=py + ph + 32, x2=px + 32, y2=py + ph + 32, stroke=ROUTED, stroke_width=2.2)
label(px + 38, py + ph + 36, "FFN seam", BODY, 10, anchor="start")
draw("line", x1=px + 114, y1=py + ph + 32, x2=px + 134, y2=py + ph + 32, stroke=SHARED, stroke_width=2.2)
label(px + 140, py + ph + 36, "MoE LDS", BODY, 10, anchor="start")
draw("line", x1=px + 208, y1=py + ph + 32, x2=px + 228, y2=py + ph + 32, stroke=DANGER, stroke_width=1.6, stroke_dasharray="5 3")
label(px + 234, py + ph + 36, "64 KiB cap", DANGER, 10, True, anchor="start")

# Right panel: Task counts / capacity (%)
qx, qy, qw, qh = 496, 82, 376, 214
box(qx, qy, qw, qh, WHITE, BORDER, sw=1.0, rx=4)
label(qx + qw / 2, qy - 9, "Task count / allowed capacity (%)", INK, 12, True)
p_min, p_max = 45.0, 108.0


def qx_map(m):
    return qx + (m - 40) / 58.0 * qw


def qy_map(pct):
    return qy + qh - (pct - p_min) / (p_max - p_min) * qh


for pv in [50, 60, 70, 80, 90, 100]:
    gy = qy_map(pv)
    is_cap = pv == 100
    draw("line", x1=qx, y1=gy, x2=qx + qw, y2=gy,
         stroke=DANGER if is_cap else HAIRLINE, stroke_width=1.6 if is_cap else 1,
         stroke_dasharray="5 3" if is_cap else "none")
    label(qx - 22, gy + 4, f"{pv}%", DANGER if is_cap else MUTED, 10, is_cap)

for mt in [42, 49, 65, 81, 96]:
    gx = qx_map(mt)
    draw("line", x1=gx, y1=qy_map(100), x2=gx, y2=qy + qh, stroke="#f1f5f9", stroke_width=1)
    label(gx, qy + qh + 14, str(mt), INK if mt in (42, 96) else MUTED, 10, mt in (42, 96))

draw("polyline", fill="none", stroke=ROUTER, stroke_width=2.0,
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['shared_units'] / r['two_shared_pass_capacity']):.1f}" for r in recs))
draw("polyline", fill="none", stroke=ROUTED, stroke_width=1.9, stroke_dasharray="5 3",
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['K1_placement_lhs'] / r['K1_placement_rhs']):.1f}" for r in recs))
draw("polyline", fill="none", stroke=SHARED, stroke_width=1.9,
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['K2_placement_lhs'] / r['K2_placement_rhs']):.1f}" for r in recs))

label(qx_map(75), qy_map(100) - 9, "M81: 256->304", SHARED, 9.5, True)
label(qx_map(97) - 40, qy_map(100) - 9, "M97 > 100%", DANGER, 9.5, True)

draw("line", x1=qx + 10, y1=qy + qh + 32, x2=qx + 30, y2=qy + qh + 32, stroke=ROUTER, stroke_width=2.2)
label(qx + 36, qy + qh + 36, "shared / 2G", BODY, 10, anchor="start")
draw("line", x1=qx + 114, y1=qy + qh + 32, x2=qx + 134, y2=qy + qh + 32, stroke=ROUTED, stroke_width=2.1, stroke_dasharray="5 3")
label(qx + 140, qy + qh + 36, "K1 seam / 352", BODY, 10, anchor="start")
draw("line", x1=qx + 234, y1=qy + qh + 32, x2=qx + 254, y2=qy + qh + 32, stroke=SHARED, stroke_width=2.1)
label(qx + 260, qy + qh + 36, "K2 seam / (G+64)", BODY, 10, anchor="start")

label(450, 351, "At M97: FFN seam (65,920 B) & MoE (66,048 B) exceed 64 KiB;  shared (612 > 608) & K1 seam (354 > 352) exceed 2-pass caps.",
      MUTED, 10.5)
save("m-limit-dashboard.svg")


# =====================================================================
# 22. dedup-lifecycle.svg
# =====================================================================
svg = canvas(
    332,
    "Dedup weight release: startup timing and rank-0 memory budget",
    "Keep native profiling first, release 640 unshared storages, then recompute KV budget for decode-only serving",
)
steps = [
    (24, 156, "Load dual weights", "165.81 GiB", PALE, INK, BORDER),
    (198, 158, "Startup profiling", "Needs both copies", SAND, ROUTER, ROUTER_BD),
    (374, 168, "Audit & release", "640 storages (-93.23 GiB)", DANGER_BG, DANGER, DANGER_BD),
    (560, 152, "Recompute KV", "145.31 GiB free", MINT, SHARED, SHARED_BD),
    (730, 146, "Decode-only", "Fallback -> error", SKY, ROUTED, ROUTED_BD),
]
for i, (sx, sw, t1, t2, fill, fg, bd) in enumerate(steps):
    card(sx, 72, sw, 52, t1, t2, fg, fill, bd, 11.5)
    if i < len(steps) - 1:
        arrow(sx + sw, 98, steps[i + 1][0], 98, BODY, sw=1.4)

label(450, 146, "Peak memory during profiling still holds both copies;  runtime KV cache gains +92.07 GiB on rank 0.",
      MUTED, 11)

label(450, 174, "Rank-0 standalone memory test (GiB):   Model footprint vs KV cache budget", BODY, 12, True)
mx0, mw, max_gib = 192, 650, 230.0


def gscale(g):
    return g / max_gib * mw


for g_tick in [0, 50, 100, 150, 200]:
    tx = mx0 + gscale(g_tick)
    draw("line", x1=tx, y1=184, x2=tx, y2=308, stroke=HAIRLINE, stroke_width=1)
    label(tx, 323, f"{g_tick}", MUTED, 9.5)
for idx, (name, model_g, kv_g, m_fill, m_fg, m_bd) in enumerate([
    ("No Mono", 96.30, 122.51, PALE, INK, BORDER),
    ("SDL304 Dual", 165.81, 53.24, SAND, ROUTER, ROUTER_BD),
    ("SDL304 Dedup", 72.08, 145.31, MINT, SHARED, SHARED_BD),
]):
    y = 188 + idx * 42
    label(98, y + 21, name, SHARED if idx == 2 else INK, 12, True)
    w1, w2 = gscale(model_g), gscale(kv_g)
    box(mx0, y, w1, 30, m_fill, m_bd, sw=1.1, rx=4)
    label(mx0 + w1 / 2, y + 19, f"Model {model_g:.2f}", m_fg, 11, True)
    box(mx0 + w1 + 3, y, w2, 30, SKY, ROUTED_BD, sw=1.1, rx=4)
    label(mx0 + w1 + 3 + w2 / 2, y + 19, f"KV {kv_g:.2f}", ROUTED, 11, True)

label(mx0 + mw + 22, 323, "GiB", MUTED, 9.5)
save("dedup-lifecycle.svg")


# =====================================================================
# 23. ffn-seam-overview.svg
# =====================================================================
svg = canvas(
    942,
    "M96 FFN seam   |   Update four residual streams for 96 tokens",
    "Build the MoE input [96, 5120] and compute 24 new mixing coefficients per token for the next layer.",
)


def draw_seam_overview():
    # In allocation order. Each dataflow node and its segment share a palette.
    parts = {
        "Reduction": (8 * 2 * 16 * 16 * 4, SKY, ROUTED, ROUTED_BD),
        "New residuals": (96 * 4 * 32 * 2, MINT, SHARED, SHARED_BD),
        "Weights": (24 * 128 * 4, SAND, ROUTER, ROUTER_BD),
        "Attention": (96 * 32 * 4, PALE, INK, BORDER),
    }
    total = sum(v[0] for v in parts.values())
    assert total == layout_model(96)["K2_seam_bytes"] == 65536

    def node(x, y, w, title, line1, line2, part=None):
        size, fill, fg, stroke = parts[part] if part else (0, WHITE, INK, BORDER)
        box(x, y, w, 78, fill, stroke, sw=1.3)
        mid = x + w / 2
        label(mid, y + 22, title, fg, 14.5, True)
        label(mid, y + 44, line1, BODY, 13)
        foot = f"LDS   {size // 1024} KiB   |   {line2}" if part else line2
        label(mid, y + 64, foot, fg if part else MUTED, 12.5, bool(part))

    # All three slices use the same range of hidden columns. K1 coefficients are shared.
    for x, title, dims in [
        (162, "Attention output", "[96, 5120]"),
        (459, "Four residual streams", "[96, 4, 5120]"),
        (747, "Projection weights", "[24, 4 x 5120]"),
    ]:
        label(x, 80, title, INK, 14, True)
        label(x, 100, dims, BODY, 14)
        arrow(x, 106, x, 120, MUTED)
        arrow(x, 158, x, 176, MUTED)
    box(24, 120, 852, 38, WHITE, BORDER, sw=1.1)
    label(450, 144, "5120 columns / 160 workgroups = 32 columns per stream    |    Each group processes all 96 tokens",
          BODY, 13.5, True)

    node(24, 176, 276, "Attention after TP4 All-Reduce",
         "FP32  [96, 32]", "BF16-rounded values", "Attention")
    node(316, 176, 286, "Old residuals and K1 coefficients",
         "BF16 [96, 4, 32]    |    FP32 [96, 24]", "Global memory (HBM)")
    node(618, 176, 258, "One weight slice",
         "FP32  [24, 4 x 32] = [24, 128]", "Global memory (HBM)")
    for x in (162, 459, 747):
        arrow(x, 254, x, 278)

    node(24, 278, 578, "Update residuals with 20 of the 24 K1 coefficients",
         "16 weights mix old streams   |   4 weights scale the Attention output", "BF16 [96, 4, 32]   |   Copy to global memory", "New residuals")
    node(618, 278, 258, "Load weights once",
         "FP32  [24, 128]", "All 16 batches", "Weights")
    for x in (144, 390, 556, 747):
        arrow(x, 356, x, 380)

    node(24, 380, 240, "Mix 4 new streams into 1",
         "Use the remaining 4 coefficients", "FP32 accumulation in VGPRs")
    node(280, 380, 220, "Sum of squares",
         "128 values per token", "FP32 wave reduction in VGPRs")
    node(516, 380, 360, "FP32 MFMA   |   6 tokens per batch",
         "[6, 128]  x  [128, 24]   |   8 waves split K",
         "VGPRs   |   Two 16 x 16 FP32 tiles per wave")
    arrow(696, 458, 696, 480, ROUTED)
    node(516, 480, 360, "Reduce across 8 waves",
         "FP32  [8, 2, 16, 16]  with padding", "Reused for each batch", "Reduction")

    for x, top in [(144, 458), (390, 458), (696, 558)]:
        arrow(x, top, x, 584)
    for x, title, shape in [
        (144, "32 mixed values", "per token"),
        (390, "1 sum", "per token"),
    ]:
        label(x + 13, 505, title, BODY, 13, True, "start")
        label(x + 13, 523, shape, MUTED, 12, anchor="start")

    # Global payloads exclude the mailbox tags. Only the right path is batched.
    for x, w, name, shape in [
        (24, 240, "RMSNorm input", "BF16  [96, 32]"),
        (280, 220, "Residual sum of squares", "FP32  [96]"),
        (516, 360, "Projection partial sums", "16 batches of FP32 [6, 24]  =  [96, 24]"),
    ]:
        box(x, 584, w, 72, WHITE, BORDER, sw=1.2, dash="5 3")
        label(x + w / 2, 603, "GLOBAL MEMORY", MUTED, 11, True)
        label(x + w / 2, 625, name, INK, 14, True)
        label(x + w / 2, 644, shape, BODY, 13)
    for x in (144, 390, 696):
        arrow(x, 656, x, 701)
    label(157, 683, "160 x 32 values", MUTED, 12, True, "start")
    label(403, 683, "160 sums", MUTED, 12, True, "start")
    label(709, 683, "160 sets of 24", MUTED, 12, True, "start")

    # Row tasks reuse a fraction of the same reduction allocation.
    for x, w, title, count, output in [
        (24, 240, "RMSNorm per token", "4 FP32 sums", "MoE input   BF16 [96, 5120]"),
        (280, 596, "Compute the next layer's coefficients per token",
         "20 x (24 projection sums + 1 sum of squares) in FP32", "Next coefficients   FP32 [96, 24]"),
    ]:
        box(x, 701, w, 104, WHITE, BORDER, sw=1.3)
        mid = x + w / 2
        label(mid, 723, title, INK, 14, True)
        label(mid, 744, "Reuse LDS   |   " + count, ROUTED, 12.5, True)
        label(mid, 770, "GLOBAL MEMORY", MUTED, 11, True)
        label(mid, 790, output, BODY, 13)

    draw("line", x1=24, y1=824, x2=876, y2=824, stroke=HAIRLINE, stroke_width=1)
    label(450, 848, "LDS per workgroup   |   64 KiB allocated once", INK, 15, True)
    x = 24
    for name, (size, fill, fg, stroke) in parts.items():
        width = 852 * size / total
        box(x, 862, width, 58, fill, stroke, sw=1.1, rx=3)
        label(x + width / 2, 885, name, fg, 14, True)
        label(x + width / 2, 906, f"{size // 1024} KiB   ({size:,} B)", BODY, 12.5)
        x += width
    assert x == 876


draw_seam_overview()
save("ffn-seam-overview.svg")


# =====================================================================
# Route-table walkthrough: gather the inputs of one expert.
# =====================================================================
def route_gather():
    # All 42 choices are visible. Expert 12 also illustrates a second tile.
    ids = [
        [3, 12, 15, 18, 23, 36],
        [7, 23, 12, 36, 52, 89],
        [3, 15, 18, 12, 52, 89],
        [18, 36, 15, 23, 12, 89],
        [23, 15, 7, 36, 52, 12],
        [52, 12, 89, 18, 23, 15],
        [12, 7, 36, 52, 89, 18],
    ]
    assert all(len(row) == len(set(row)) == 6 for row in ids)
    order = sorted((e, 6 * t + k) for t, row in enumerate(ids) for k, e in enumerate(row))
    assert order[:5] == [(3, 0), (3, 12), (7, 6), (7, 26), (7, 37)]
    assert order[11] == (12, 36)
    label(260, 83, "Router output   |   Expert IDs", INK, 14, True)
    label(720, 83, "Input to expert 7", ROUTED, 14, True)
    label(720, 106, "3 rows of X, each with 5,120 values", MUTED, 12.5)
    for k in range(6):
        label(134 + 66 * k, 110, f"Choice {k}", MUTED, 12, True)
    n = 0
    for t, row in enumerate(ids):
        y = 136 + 37 * t
        active = 7 in row
        label(56, y + 5, f"Token {t}", ROUTED if active else MUTED, 13, active)
        for k, expert in enumerate(row):
            x = 134 + 66 * k
            fg, bg, edge = (ROUTED, SKY, ROUTED_BD) if expert == 7 else (MUTED, WHITE, HAIRLINE)
            box(x - 30, y - 16, 60, 32, bg, edge, sw=1.2, rx=4)
            label(x, y + 5, str(expert), fg, 14, expert == 7)
        if active:
            dest = 199 + n * 54
            draw("line", x1=495, y1=y, x2=531, y2=y, stroke=ROUTED_BD, stroke_width=1.5)
            draw("line", x1=531, y1=y, x2=531, y2=dest, stroke=ROUTED_BD, stroke_width=1.5)
            arrow(531, dest, 567, dest, ROUTED_BD)
            box(568, dest - 24, 304, 48, SKY, ROUTED_BD, sw=1.2)
            label(720, dest + 5, f"X[{t}, :]    (token {t})", ROUTED, 14, True)
            n += 1
    assert n == 3


svg = canvas(
    396, "Which tokens selected expert 7?",
    "Each cell holds an expert ID. A match selects the entire input row for that token.",
)
route_gather()
save("route-gather.svg")


# Expert 7: the same row indexes activations and sorted pick IDs.
def route_down_lookup():
    label(235, 82, "HBM   |   SwiGLU activations  [42, 576]", ROUTED, 14, True)
    label(665, 82, "LDS   |   Sorted pick IDs  [42]", ROUTER, 14, True)
    for row, pick in enumerate((6, 26, 37), start=2):
        y = 96 + 39 * (row - 2)
        focus = row == 3
        token, col = divmod(pick, 6)
        for x, fg, bg, edge, name, value in [
            (56, ROUTED, SKY, ROUTED_BD, f"Row {row}", f"576 values for token {token}"),
            (486, ROUTER, SAND, ROUTER_BD, f"Index {row}", f"Pick ID {pick}   =   {token} × 6 + {col}"),
        ]:
            box(x, y, 358, 33, bg if focus else WHITE, edge if focus else HAIRLINE, sw=1.3, rx=4)
            color = fg if focus else MUTED
            label(x + 48, y + 21, name, color, 13, True)
            label(x + 223, y + 21, value, color, 13, focus)
    draw("line", x1=414, y1=151, x2=486, y2=151, stroke=BORDER, stroke_dasharray="4 4")
    # Branch from the highlighted cells, avoiding the neighboring rows.
    for x, side, fg in [(56, 26, ROUTED_BD), (844, 874, ROUTER_BD)]:
        draw("line", x1=x, y1=151, x2=side, y2=151, stroke=fg, stroke_width=1.5)
        draw("line", x1=side, y1=151, x2=side, y2=257, stroke=fg, stroke_width=1.5)
        arrow(side, 257, x, 257, fg)
    card(56, 229, 358, 56, "Down projection for row 3",
         "[1, 576] × [576, 16]  =  [1, 16]", ROUTED, SKY, ROUTED_BD)
    card(486, 229, 358, 56, "LDS   |   Routing weight for pick 26",
         "divmod(26, 6) = (4, 2)    |    weight[4, 2] = 0.25", ROUTER, SAND, ROUTER_BD)
    for x, name, fg in [(235, "16 values", ROUTED), (665, "One scalar", ROUTER)]:
        arrow(x, 285, x, 323, fg)
        label(x + 12, 308, name, fg, 12, True, "start")
    card(147, 323, 606, 36, "Multiply all 16 values by 0.25, then round to BF16",
         color=INK, fill=PALE, stroke=BORDER)
    arrow(450, 359, 450, 383, SHARED)
    card(147, 383, 606, 50, "LDS   |   Weighted outputs  [42, 16]",
         "Write 16 BF16 values at index 26 for token 4, choice 2", SHARED, MINT, SHARED_BD)


svg = canvas(
    454, "Expert 7   |   Read row 3, write to index 26",
    "One down task covers 16 output columns. The same index selects the activation row and the pick ID.",
)
route_down_lookup()
save("route-down-lookup.svg")
