#!/usr/bin/env python3
"""Generate all 22 unified SVG figures for mechanism-m96-kernel.md (stdlib only)."""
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
            root, "text", x="450", y="26", fill=INK,
            **{
                "text-anchor": "middle",
                "font-size": "15.5",
                "font-family": FONT,
                "font-weight": "700",
            },
        )
        t.text = title
        s = ET.SubElement(
            root, "text", x="450", y="44", fill=MUTED,
            **{
                "text-anchor": "middle",
                "font-size": "11.5",
                "font-family": FONT,
                "font-weight": "400",
            },
        )
        s.text = subtitle
        ET.SubElement(
            root, "line", x1="24", y1="54", x2="876", y2="54",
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


def label(x, y, text, color=INK, size=12, bold=False, anchor="middle"):
    el = draw(
        "text", x=x, y=y, fill=color, text_anchor=anchor,
        font_size=size, font_family=FONT, font_weight=700 if bold else 400,
    )
    el.text = text
    return el


def pill(x, y, w, h, text, fill, fg, stroke=None, size=10.5):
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


def card(x, y, w, h, title, caption=None, color=INK, fill=PALE, stroke=None, tsize=12.5, sub_color=None):
    box(x, y, w, h, fill, stroke or color, sw=1.4, rx=6)
    if caption:
        label(x + w / 2, y + h / 2 - 4, title, color, tsize, True)
        label(x + w / 2, y + h / 2 + 13, caption, sub_color or MUTED, 10.5)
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
draw("path", d="M278 192 H176", fill="none", stroke=BORDER, stroke_width=1.5)
arrow(176, 192, 176, 232, BODY)

# K2 container
box(24, 222, 852, 72, MINT, SHARED_BD, sw=1.2, rx=7)
pill(38, 244, 48, 28, "K2", SHARED, WHITE, SHARED, 12.5)
card(102, 234, 148, 48, "Attention + O-proj", "[M, 2048] x [5120, 2048]^T", SHARED, WHITE, SHARED_BD)
card(276, 234, 116, 48, "All-Reduce #1", "TP4 attn sum", INK, PALE, BORDER)
card(418, 234, 128, 48, "FFN seam", "mHC + RMSNorm", SHARED, WHITE, SHARED_BD)
card(572, 234, 134, 48, "MoE (shared+routed)", "FP32 acc, top-6", SHARED, WHITE, SHARED_BD)
card(732, 234, 128, 48, "All-Reduce #2", "TP4 MoE sum", INK, PALE, BORDER)
for a, b in [(250, 276), (392, 418), (546, 572), (706, 732)]:
    arrow(a, 258, b, 258, SHARED)

arrow(450, 294, 450, 308, MUTED)
label(450, 320, "To next layer:  updated residuals  +  MoE output  +  new 24 mixing coefficients", MUTED, 11)
save("layer-launches.svg")


# =====================================================================
# 2. moe-tp4.svg
# =====================================================================
svg = canvas(
    598,
    "MoE on one TP4 rank and the final All-Reduce",
    "TP4 shards the intermediate dim (2304 -> 576/rank); both experts quantize X and SwiGLU output to MXFP8",
)
# Input X
box(24, 68, 608, 42, PALE, BORDER, sw=1.2)
label(328, 93, "X after FFN seam RMSNorm     [M, 5120]     BF16  (replicated on all 4 ranks)", INK, 12.5, True)

# Shared & Routed columns
for cx, title, rows, wt, col, fill, bd in [
    (168, "Shared expert (M rows)", "M", "MXFP8", SHARED, MINT, SHARED_BD),
    (488, "One routed expert (R rows)", "R", "MXFP4", ROUTED, SKY, ROUTED_BD),
]:
    arrow(cx, 110, cx, 132, col)
    card(cx - 144, 132, 288, 50, title, f"Quantize X -> [{rows}, 5120]  MXFP8", col, fill, bd)
    steps = [
        (202, f"Gate and up  ({wt})", f"[{rows}, 5120] x [576, 5120]^T  ->  FP32 [{rows}, 576]", WHITE),
        (280, f"SwiGLU  [{rows}, 576]", "Clamp, BF16 round, quantize to MXFP8", fill),
        (350, f"Down  ({wt})", f"[{rows}, 576] x [5120, 576]^T  ->  partial [{rows}, 5120]", WHITE),
    ]
    for y, t1, t2, bg in steps:
        arrow(cx, y - 20, cx, y, col)
        card(cx - 144, y, 288, 54, t1, t2, col, bg, bd, 12)

# Router sidebar
arrow(632, 89, 676, 89, ROUTER)
card(676, 68, 200, 42, "Router", "Scores  [M, 384]", ROUTER, SAND, ROUTER_BD, 12)
arrow(776, 110, 776, 132, ROUTER)
card(676, 132, 200, 50, "Top-6 per token", "Expert IDs  [M, 6]", ROUTER, SAND, ROUTER_BD, 12)
arrow(676, 157, 632, 157, ROUTER, dashed=True)
arrow(776, 182, 776, 266, ROUTER, dashed=True)
card(676, 266, 200, 48, "Routing weights", "[M, 6]  (FP32)", ROUTER, SAND, ROUTER_BD, 12)
arrow(776, 314, 776, 426, ROUTER, dashed=True)

# Weighted combine
arrow(488, 404, 488, 426, ROUTED)
card(344, 426, 532, 48, "Weighted sum of 6 routed outputs per token",
     "Combine 6M routed rows in top-6 order -> [M, 5120] partial sum", ROUTED, SKY, ROUTED_BD, 12)

# Add & All-Reduce
arrow(168, 404, 168, 496, SHARED)
arrow(488, 474, 488, 496, ROUTED)
box(24, 496, 608, 38, PALE, BORDER, sw=1.2)
label(328, 520, "Add shared + routed on this rank     [M, 5120]", INK, 12.5, True)
arrow(328, 534, 328, 550, INK)
box(24, 550, 608, 36, INK, INK)
label(328, 572, "TP4 All-Reduce  (rank 0 -> 3 FP32 sum, round to BF16)", WHITE, 12.5, True)
arrow(632, 568, 676, 568, INK)
card(676, 550, 200, 36, "Output  [M, 5120]", None, INK, PALE, BORDER, 12)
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
label(321, 310, "Even M = 43 triggers a full extra row (576 cols / 16 = 36 tasks)", ROUTED, 12, True)
label(321, 329, "Tasks #252-#255 use the 4 idle WGs;  #256-#287 wrap back to WGs 0-31 in pass 2 (Section 2).", BODY, 10.8)
save("shared-grid-m42-m48.svg")


# =====================================================================
# 4. shared-gate-lds.svg
# =====================================================================
svg = canvas(
    284,
    "Shared gate projection: 40 K-steps -> 8 partial sums in LDS",
    "Each of 8 waves accumulates 5 interleaved K-steps in VGPRs before writing one 16x16 FP32 tile (1,024 B)",
)
box(24, 68, 852, 58, SKY, ROUTED_BD, sw=1.2)
label(84, 93, "LDS (red)", ROUTED, 12.5, True)
label(84, 111, "8,192 B", MUTED, 11)

label(84, 152, "40 K-steps", INK, 12, True)
label(84, 168, "5 per wave", MUTED, 10.5)
label(84, 224, "VGPRs", SHARED, 12, True)
label(84, 240, "16 x 16 FP32", MUTED, 10.5)
label(84, 255, "(4/lane)", MUTED, 10)

for wave in range(8):
    x = 186 + 88 * wave
    box(x - 32, 78, 72, 38, WHITE, ROUTED_BD, sw=1.1, rx=5)
    label(x + 4, 96, f"W{wave}", ROUTED, 11, True)
    label(x + 4, 110, "1,024 B", MUTED, 9.5)
    label(x, 146, f"Wave {wave}", BODY, 10.5, True)
    for step in range(5):
        draw("rect", x=x - 30 + 12.5 * step, y=154, width=9.5, height=14, rx=2, fill=SHARED)
    arrow(x, 173, x, 200, SHARED, sw=1.3)
    draw("rect", x=x - 28, y=202, width=56, height=56, rx=3, fill=MINT, stroke=SHARED, stroke_width=1.2)
    grid = " ".join(f"M{x - 28 + i} 202v56 M{x - 28} {202 + i}h56" for i in range(7, 56, 7))
    draw("path", d=grid, stroke=SHARED_BD, stroke_width=0.6)
    draw("path", d=f"M{x + 28} 230 h8 q4 0 4 -4 V134 q0 -4 -4 -4 H{x + 8} q-4 0 -4 -4",
         fill="none", stroke=ROUTED, stroke_width=1.4)
    arrow(x + 4, 126, x + 4, 116, ROUTED, sw=1.4)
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
    pill(bx - 28, 152, 56, 18, btxt, SAND, ROUTER, ROUTER_BD, 9.5)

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
label(172, 174, "Write + tag", SHARED, 10.5, True)
arrow(382, 142, 382, 192, SHARED)
label(446, 174, "Spin until tag matches", SHARED, 10.5, True)
arrow(768, 192, 768, 142, ROUTER)
label(732, 174, "Store FP8", ROUTER, 10.5, True)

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

arrow(618, 270, 668, 270, ROUTER)
card(668, 238, 190, 66, "Quantize each row", "32 FP8 values + 1 scale  (x6 rows)", ROUTER, SAND, ROUTER_BD, 11.5)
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
    336,
    "M48 two-pass shared execution: LDS reuse without grid barrier",
    "Workgroup A writes Task 0 and Task 256 to disjoint HBM rows; Workgroup B waits per-pair via round tags",
)
for y, name, fg in [(104, "Workgroup A", SHARED), (198, "HBM Mailbox", ROUTER), (288, "Workgroup B", ROUTED)]:
    label(82, y, name, fg, 12, True)

for x, task in [(164, 0), (582, 256)]:
    row, col = divmod(task, 36)
    row, col = row * 6, col * 16
    mid = x + 146
    card(x, 76, 292, 52, f"Task {task}   |   Cols {col}-{col + 15}", "Computes left half of pair", SHARED, MINT, SHARED_BD, 11.5)
    arrow(mid, 128, mid, 170, SHARED)
    label(mid + 34, 154, "Write", SHARED, 10.5, True)
    card(x, 170, 292, 52, f"Rows {row}-{row + 5}   |   Cols {col}-{col + 15}", "Disjoint HBM addresses", ROUTER, SAND, ROUTER_BD, 11.5)
    arrow(mid, 222, mid, 260, ROUTED)
    label(mid + 34, 246, "Read", ROUTED, 10.5, True)
    card(x, 260, 292, 52, f"Task {task + 1}   |   Cols {col + 16}-{col + 31}",
         f"Quantizes cols {col}-{col + 31}", ROUTED, SKY, ROUTED_BD, 11.5)

for y, col in [(102, SHARED), (286, ROUTED)]:
    arrow(456, y, 582, y, col)
    label(519, y - 10, "Reuse LDS", col, 10.5, True)
save("shared-two-passes.svg")


# =====================================================================
# 13. seam-dependencies.svg
# =====================================================================
svg = canvas(
    262,
    "Seam data dependencies for one token",
    "160 column-split residual updates feed two independent row-wise reductions (RMSNorm and 24 coefficients)",
)
label(144, 76, "160 workgroups (pass 1)", MUTED, 11, True)
label(460, 76, "Per-group output", MUTED, 11, True)
label(752, 76, "Row-wise task (all 160)", MUTED, 11, True)

box(24, 92, 240, 146, PALE, BORDER, sw=1.2, rx=7)
label(144, 126, "Update 4-stream residuals", INK, 12.5, True)
label(144, 152, "4 streams × 32 cols", BODY, 11.5)
label(144, 172, "= 128 new values / token", MUTED, 11)
pill(88, 196, 112, 22, "One token slice", WHITE, BODY, BORDER, 10)

for y, t1, s1, t2, s2, fg, fill, bd in [
    (92, "Mix 4 streams", "32 values / group", "RMSNorm", "160 × 32 = 5,120 values", SHARED, MINT, SHARED_BD),
    (180, "Project + sum squares", "24 partial + 1 sq sum", "Compute 24 coeffs", "160 × (24 + 1) values", ROUTED, SKY, ROUTED_BD),
]:
    arrow(264, y + 29, 326, y + 29, fg)
    card(326, y, 268, 58, t1, s1, fg, fill, bd, 12)
    arrow(594, y + 29, 634, y + 29, fg)
    card(634, y, 242, 58, t2, s2, fg, fill, bd, 12)
save("seam-dependencies.svg")


# =====================================================================
# 14. seam-grid-wrap.svg
# =====================================================================
svg = canvas(
    350,
    "Seam task wrap-around at M96  (160 + 2M = 352 tasks)",
    "Assign by task_id % grid_size.  Pass 1 updates residuals (0..159) before any wrapped row task runs.",
)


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
        label(sx + sw / 2, y + 22, txt, fg, 10.5 if sw < 120 else 11, True)
    box(x0, y + 44, gw, 34, WHITE, BORDER, sw=1.0, rx=4, dash="4 3")
    label(x0 - 12, y + 65, "Pass 2", MUTED, 10.5, True, anchor="end")
    for a, b, txt, fill, fg, bd in segs_p2:
        sx, sw = x0 + a * scale, (b - a) * scale
        box(sx, y + 44, sw, 34, fill, bd, sw=1.1, rx=4)
        label(sx + sw / 2, y + 65, txt, fg, 9.8 if sw < 120 else 11, True)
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
     (256, 304, "RMSNorm  256..303", MINT, SHARED, SHARED_BD)],
    [(0, 48, "RMSNorm 304..351", MINT, SHARED, SHARED_BD)],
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
# 16. moe-lds-reuse.svg
# =====================================================================
svg = canvas(
    300,
    "LDS reuse within one workgroup in MoE (M96)",
    "Four non-overlapping regions share 65,536 B across five phases; each region reserves its largest phase",
)
for i, name in enumerate(["Router", "Shared g/u", "Build table", "Routed g/u", "Down"]):
    label(268 + i * 124, 76, name, BODY, 11, True)

for i, (name, sub, fg, fill, bd, cells) in enumerate([
    ("red", "8,192 B", ROUTED, SKY, ROUTED_BD,
     [(0, 1, "Router", "8,192 B"), (1, 1, "Gate, then up", "8,192 B"), (2, 1, "Sort tmp", "6,400 B"),
      (3, 1, "Gate / up", "6,144 B"), (4, 1, "Shared down", "8,192 B")]),
    ("stage", "47,136 B", SHARED, MINT, SHARED_BD,
     [(1, 1, "Shared X", "34,752 B"), (3, 1, "Routed X", "34,752 B"),
      (4, 1, "In + 2 slots", "47,136 B")]),
    ("tab", "9,808 B", ROUTER, SAND, ROUTER_BD,
     [(2, 1, "Write", "9,808 B"), (3, 2, "Read the same compact table", "9,808 B")]),
    ("pair", "384 B", INK, PALE, BORDER,
     [(1, 1, "Quantize", "384 B"), (4, 1, "Combine", "384 B")]),
]):
    y = 88 + 48 * i
    label(92, y + 18, name, fg, 12.5, True)
    label(92, y + 33, sub, MUTED, 10)
    for start, count, caption, btxt in cells:
        x, w = 208 + start * 124, 124 * count - 6
        box(x, y, w, 40, fill, bd, sw=1.1, rx=5)
        label(x + w / 2, y + 17, caption, fg, 11, True)
        label(x + w / 2, y + 32, btxt, MUTED, 9.5)

label(450, 286, "Total:  8,192 (red) + 9,808 (tab) + 384 (pair) + 47,136 (stage) + 8 (tls) + 8 (pad)  =  65,536 B (exact 64 KiB)",
      MUTED, 10.5)
save("moe-lds-reuse.svg")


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
    label(98, y + 17, title, INK, 12, True)
    label(98, y + 32, sub, MUTED, 10)
    cx = x0
    for val, txt, fill, fg, bd in segs:
        sw = bscale(val)
        box(cx, y, sw, 38, fill, bd, sw=1.0, rx=3)
        if sw >= 64:
            label(cx + sw / 2, y + 16, txt, fg, 10, True)
            label(cx + sw / 2, y + 30, f"{val:,}", MUTED, 9.5)
        elif sw >= 38:
            label(cx + sw / 2, y + 23, txt, fg, 9.5, True)
        cx += sw
    if overflow_b > 0:
        label(cx + 8, y + 16, f"{total_b:,} B", DANGER, 11, True, anchor="start")
        label(cx + 8, y + 31, f"+{overflow_b:,} B", DANGER, 10, True, anchor="start")
    else:
        label(cx + 8, y + 23, f"{total_b:,} B (exact)", SHARED, 11, True, anchor="start")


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

label(450, 206, "MoE  (M96, 2 down task slots, reduction = 8,192 B)", BODY, 12, True)
draw_lds_bar(
    218, "Uncompacted tab", "32-bit route table",
    [(8192, "red", SKY, ROUTED, ROUTED_BD),
     (17296, "tab (17,296 B)", DANGER_BG, DANGER, DANGER_BD),
     (47136, "stage (47,136 B)", MINT, SHARED, SHARED_BD)],
    73024, 7488,
)
draw_lds_bar(
    268, "SDL304 compact tab", "Saves 7,488 B",
    [(8192, "red", SKY, ROUTED, ROUTED_BD),
     (9808, "tab", SAND, ROUTER, ROUTER_BD),
     (47136, "stage (in + 2 down slots)", MINT, SHARED, SHARED_BD)],
    65536, 0,
)

lx = x0 + bscale(65536)
draw("line", x1=lx, y1=78, x2=lx, y2=318, stroke=DANGER, stroke_width=2, stroke_dasharray="5 3")
label(lx, 333, "65,536 B (64 KiB CU limit)", DANGER, 11, True)
label(x0, 333, "0 B", MUTED, 10)
label(450, 353, "SDL304 MoE offsets:  red [0..8,192)  |  tab [8,192..18,000)  |  pair [18,000..18,384)  |  stage [18,384..65,520)  |  tls+pad [65,520..65,536)",
      MUTED, 10)
save("lds-m96-budget.svg")


# =====================================================================
# 19. route-order.svg
# =====================================================================
svg = canvas(
    302,
    "Pick #26 keeps its identity across two orderings",
    "divmod(26, 6) = (token 4, pick 2): gate/up reads row 4 of X; down writes token 4's Pick 2 slot",
)
label(100, 92, "Token 4", ROUTER, 12, True)
label(100, 108, "top-6 order", MUTED, 10.5)
for k in range(6):
    x = 188 + 114 * k
    hi = k == 2
    card(x, 72, 104, 52, f"ID {24 + k}", f"Pick {k}",
         ROUTER if hi else INK, SAND if hi else PALE, ROUTER if hi else BORDER, 12.5)

arrow(468, 124, 468, 162, ROUTER)
pill(510, 134, 152, 20, "Pick 2 selects expert 7", SAND, ROUTER, ROUTER_BD, 10)

label(100, 186, "Expert 7", ROUTED, 12, True)
label(100, 202, "token order", MUTED, 10.5)
for i, t in enumerate((1, 4, 6)):
    x = 188 + 188 * i
    hi = i == 1
    card(x, 164, 174, 52, ("First", "Second: ID 26", "Third")[i], f"Token {t}",
         ROUTER if hi else ROUTED, SAND if hi else SKY, ROUTER if hi else ROUTED_BD, 12)

arrow(468, 216, 468, 240, ROUTER)
box(24, 242, 852, 42, PALE, BORDER, sw=1.1, rx=6)
label(238, 267, "gate/up reads row 4 of X   (26 // 6 = 4)", ROUTED, 12, True)
draw("line", x1=450, y1=250, x2=450, y2=276, stroke=BORDER, stroke_width=1)
label(662, 267, "down writes token 4, pick 2   (26 % 6 = 2)", ROUTED, 12, True)
save("route-order.svg")


# =====================================================================
# 20. route-table-compact.svg
# =====================================================================
svg = canvas(
    350,
    "M96 route table: borrowing red and compacting tab (4,324 -> 2,452 words)",
    "All units in 32-bit words (4 B each).  Temporary sorting data shares the idle 8,192 B reduction buffer.",
)
label(450, 74, "1. Temporary sorting arrays borrow red (2,048 words = 8,192 B)", BODY, 12, True)
rx, rw = 44, 812


def wscale(w):
    return w / 2048.0 * rw


for a, b, txt, sub, fill, fg, bd in [
    (0, 64, "pre", "64w", PALE, INK, BORDER),
    (64, 1216, "384 expert bitmaps × 3 words", "1,152 words (4,608 B)", SAND, ROUTER, ROUTER_BD),
    (1216, 1600, "tmp idx (384 experts)", "384w (1,536 B)", SKY, ROUTED, ROUTED_BD),
    (1600, 2048, "unused", "448w", WHITE, MUTED, HAIRLINE),
]:
    sx, sw = rx + wscale(a), wscale(b - a)
    box(sx, 86, sw, 42, fill, bd, sw=1.0, rx=3)
    label(sx + sw / 2, 104, txt, fg, 10.5 if sw >= 90 else 9.5, True)
    label(sx + sw / 2, 119, sub, MUTED, 9.5)
    label(sx, 141, str(a), MUTED, 9.5)
label(rx + rw, 141, "2048", MUTED, 9.5)

box(rx, 150, rw, 24, MINT, SHARED_BD, sw=1.0, rx=4)
label(rx + rw / 2, 166, "workgroup barrier  ->  all 2,048 words reused for FP32 reduction  (routed gate/up: 1,536w, shared down: 2,048w)",
      SHARED, 10.5, True)

label(450, 198, "2. Persistent route table (tab) shrinks by 7,488 B  (17,296 B -> 9,808 B)", BODY, 12, True)
tx0, tw = 166, 680


def tscale(b):
    return b / 18000.0 * tw


label(84, 232, "Before (32-bit)", INK, 11.5, True)
cx = tx0
for val, txt, fill, fg, bd in [
    (6148, "fixed 32-bit", PALE, INK, BORDER),
    (1536, "tmp", SKY, ROUTED, ROUTED_BD),
    (2304, "dead map", DANGER_BG, DANGER, DANGER_BD),
    (7304, "4 index tables (32-bit: 1,826w)", SAND, ROUTER, ROUTER_BD),
]:
    sw = tscale(val)
    box(cx, 212, sw, 34, fill, bd, sw=1.0, rx=3)
    if sw >= 56:
        label(cx + sw / 2, 233, txt, fg, 10.5, True)
    cx += sw
label(cx + 8, 233, "17,296 B", DANGER, 11, True, anchor="start")

label(84, 286, "After (SDL304)", SHARED, 11.5, True)
cx = tx0
for val, txt, fill, fg, bd in [
    (6148, "fixed 32-bit (1,537w)", PALE, INK, BORDER),
    (3656, "Int16 (914w)", MINT, SHARED, SHARED_BD),
]:
    sw = tscale(val)
    box(cx, 266, sw, 34, fill, bd, sw=1.0, rx=3)
    label(cx + sw / 2, 287, txt, fg, 10.5, True)
    cx += sw
label(cx + 12, 287, "9,808 B  (-7,488 B, exact 64 KiB fit)", SHARED, 11, True, anchor="start")

for i, (txt, fg, fill, bd) in enumerate([
    ("Move tmp idx to red:  -384w (-1,536 B)", ROUTED, SKY, ROUTED_BD),
    ("Drop dead expert map:  -576w (-2,304 B)", DANGER, DANGER_BG, DANGER_BD),
    ("Pack 4 tables as Int16:  -912w (-3,648 B)", SHARED, MINT, SHARED_BD),
]):
    pill(44 + i * 276, 314, 260, 22, txt, fill, fg, bd, 10)
save("route-table-compact.svg")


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

label(lx_map(53), ly_map(49000) + 12, "BF16 res.", ROUTED, 9.5, True)
label(lx_map(70), ly_map(55800) + 12, "6-col red", SHARED, 9.5, True)
label(lx_map(85), ly_map(56400) + 12, "Int16 tab", SHARED, 9.5, True)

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
p_min, p_max = 45.0, 105.0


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
    draw("line", x1=gx, y1=qy, x2=gx, y2=qy + qh, stroke="#f1f5f9", stroke_width=1)
    label(gx, qy + qh + 14, str(mt), INK if mt in (42, 96) else MUTED, 10, mt in (42, 96))

draw("polyline", fill="none", stroke=ROUTER, stroke_width=2.0,
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['shared_units'] / r['two_shared_pass_capacity']):.1f}" for r in recs))
draw("polyline", fill="none", stroke=ROUTED, stroke_width=1.9, stroke_dasharray="5 3",
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['K1_placement_lhs'] / r['K1_placement_rhs']):.1f}" for r in recs))
draw("polyline", fill="none", stroke=SHARED, stroke_width=1.9,
     points=" ".join(f"{qx_map(r['M']):.1f},{qy_map(100.0 * r['K2_placement_lhs'] / r['K2_placement_rhs']):.1f}" for r in recs))

label(qx_map(79), qy_map(100) - 8, "M81: 256->304", SHARED, 9.5, True)
label(qx_map(97) - 34, qy_map(101.6), "M97 > 100%", DANGER, 9.5, True)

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

for g_tick in [0, 50, 100, 150, 200]:
    tx = mx0 + gscale(g_tick)
    draw("line", x1=tx, y1=184, x2=tx, y2=314, stroke=HAIRLINE, stroke_width=1)
    label(tx, 323, f"{g_tick}", MUTED, 9.5)
label(mx0 + mw + 22, 323, "GiB", MUTED, 9.5)
save("dedup-lifecycle.svg")
