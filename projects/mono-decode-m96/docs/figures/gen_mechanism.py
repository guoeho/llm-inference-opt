#!/usr/bin/env python3
"""Generate the figures in mechanism-m96-kernel.md using the Python standard library."""
from pathlib import Path
from xml.etree import ElementTree as ET

INK, SHARED, ROUTED, ROUTER = "#183349", "#07685e", "#205999", "#914919"
WHITE, PALE, MINT, SKY, SAND = "#ffffff", "#eff4f8", "#eaf7f3", "#edf5ff", "#fff5e9"


def canvas(height, title):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                      width="900", height=str(height), viewBox=f"0 0 900 {height}")
    ET.SubElement(root, "title").text = title
    ET.SubElement(root, "rect", width="900", height=str(height), fill=WHITE)
    return root


def save(filename):
    ET.indent(svg)
    ET.ElementTree(svg).write(Path(__file__).with_name(filename), encoding="utf-8")


def draw(tag, **attrs):
    return ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def box(x, y, w, h, fill, color):
    draw("rect", x=x, y=y, width=w, height=h, rx=9, fill=fill, stroke=color, stroke_width=1.5)


def label(x, y, text, color=INK, size=16, bold=False):
    draw("text", x=x, y=y, fill=color, text_anchor="middle", font_size=size,
         font_family="Arial, Helvetica, sans-serif", font_weight=700 if bold else 400).text = text


def arrow(x, y, end_x, end_y, color=INK, dashed=False):
    assert (x == end_x) != (y == end_y)
    dx = (end_x > x) - (end_x < x)
    dy = (end_y > y) - (end_y < y)
    a, b = end_x - 9 * dx, end_y - 9 * dy
    draw("line", x1=x, y1=y, x2=a, y2=b, stroke=color, stroke_width=2,
         stroke_dasharray="5 4" if dashed else "none")
    draw("polygon", fill=color, points=f"{end_x},{end_y} {a-5*dy},{b+5*dx} {a+5*dy},{b-5*dx}")


def node(x, y, w, title, caption, color=INK, fill=PALE):
    box(x, y, w, 62, fill, color)
    label(x+w//2, y+25, title, color, 18, True)
    label(x+w//2, y+48, caption)


svg = canvas(672, "MoE on one TP4 rank and the final All-Reduce")
box(18, 16, 632, 54, "#eff4f8", INK)
label(334, 49, "X after RMSNorm     [M, 5120]     BF16", size=19, bold=True)

for x, name, rows, weight, color, tint in [
    (170, "Shared expert", "M", "MXFP8", SHARED, MINT),
    (498, "One routed expert", "R", "MXFP4", ROUTED, SKY),
]:
    arrow(x, 70, x, 96, color)
    box(x-152, 96, 304, 58, tint, color)
    label(x, 119, name, color, 19, True)
    label(x, 142, f"Quantized X    [{rows}, 5120]    MXFP8")
    for y, op, result in [
        (180, f"Gate and up   ({weight} weights)", f"FP32 sums    [{rows}, 576] each"),
        (280, f"SwiGLU    [{rows}, 576]", "Quantize BF16 to MXFP8"),
        (358, f"Down   ({weight} weights)", f"Partial sum   [{rows}, 5120]"),
    ]:
        arrow(x, y-26, x, y, color)
        product = {180: f"[{rows}, 5120] x [576, 5120]^T",
                   358: f"[{rows}, 576] x [5120, 576]^T"}.get(y)
        height = 74 if product else 52
        box(x-152, y, 304, height, WHITE if product else tint, color)
        label(x, y+21, op, color, 17, True)
        if product:
            label(x, y+43, product)
        label(x, y+height-10, result)

# Router scores select rows. Weights are consumed only after down.
arrow(650, 43, 694, 43, ROUTER)
box(694, 16, 188, 54, "#fff5e9", ROUTER)
label(788, 39, "Router", ROUTER, 18, True)
label(788, 59, "Scores   [M, 384]")
arrow(788, 70, 788, 96, ROUTER)
box(694, 96, 188, 58, "#fff5e9", ROUTER)
label(788, 119, "Top 6 per token", ROUTER, 17, True)
label(788, 142, "Expert IDs   [M, 6]")
arrow(694, 125, 650, 125, ROUTER, True)
arrow(788, 154, 788, 273, ROUTER, True)
label(788, 295, "Routing weights", ROUTER, 17, True)
label(788, 317, "[M, 6]", ROUTER)
arrow(788, 329, 788, 458, ROUTER, True)
arrow(498, 432, 498, 458, ROUTED)
box(346, 458, 536, 58, "#edf5ff", ROUTED)
label(614, 482, "Weighted sum of 6 routed outputs per token", ROUTED, 17, True)
label(614, 504, "Combine 6M routed rows into one partial sum   [M, 5120]")

arrow(170, 432, 170, 544, SHARED)
arrow(498, 516, 498, 544, ROUTED)
box(18, 544, 632, 46, "#eff4f8", INK)
label(334, 573, "Add on this rank     [M, 5120]", INK, 18, True)
arrow(334, 590, 334, 614)
box(18, 614, 632, 42, INK, INK)
label(334, 641, "TP4 All-Reduce", "#ffffff", 18, True)
arrow(650, 635, 694, 635)
box(694, 614, 188, 42, "#eff4f8", INK)
label(788, 641, "Output   [M, 5120]", INK, 17, True)

save("moe-tp4.svg")

# Each wave accumulates five K steps before sharing its tile with other waves.
svg = canvas(286, "Shared gate projection from 40 K steps to 8 FP32 partial sums in LDS")
box(10, 10, 880, 66, SKY, ROUTED)
label(76, 37, "LDS", ROUTED, 19, True)
label(76, 60, "8,192 B", ROUTED, 17)
label(76, 119, "40 K steps", size=17, bold=True)
label(76, 144, "5 per wave", size=16)
label(76, 213, "VGPRs", SHARED, 19, True)
label(76, 235, "16 x 16", SHARED, 16)
label(76, 255, "FP32", SHARED, 16)
for wave in range(8):
    x = 171 + 93 * wave
    box(x-31, 21, 84, 44, WHITE, ROUTED)
    label(x+11, 49, "1,024 B", ROUTED, 16, True)
    label(x, 118, f"Wave {wave}", size=16, bold=True)
    for step in range(5):
        draw("rect", x=x-31+13*step, y=132, width=10, height=16, rx=2, fill=SHARED)
    arrow(x, 154, x, 195, SHARED)
    draw("rect", x=x-32, y=195, width=64, height=64, fill=SHARED)
    grid = " ".join(f"M{x-32+i} 195v64 M{x-32} {195+i}h64" for i in range(4, 64, 4))
    draw("path", d=grid, stroke=WHITE, stroke_width=0.6)
    for path in (f"M{x+32} 227 h10 q6 0 6 -6 V98", f"M{x+48} 98 q0 -6 -6 -6 H{x+17} q-6 0 -6 -6"):
        draw("path", d=path, fill="none", stroke=ROUTED, stroke_width=2)
    arrow(x+11, 86, x+11, 65, ROUTED)
save("shared-gate-lds.svg")

# Reads finish before the next projection overwrites the same LDS buffer.
svg = canvas(228, "Workgroup synchronization before reading and reusing the LDS buffer")
box(10, 12, 754, 141, PALE, INK)
label(387, 40, "One LDS buffer for partial sums   (8,192 B)", size=18, bold=True)
for x, op, ink, fill in [(22, "gate", SHARED, MINT), (430, "up", ROUTED, SKY)]:
    node(x, 74, 118, "Write " + op, "8 waves", ink, fill)
    arrow(x+118, 111, x+196, 111, ink)
    label(x+157, 81, "All writes", ink, 15)
    label(x+157, 99, "done", ink, 15)
    node(x+196, 74, 126, "Reduce " + op, "96 threads", ink, WHITE)
arrow(344, 111, 430, 111)
label(387, 81, "All reads", size=15)
label(387, 99, "done", size=15)
box(792, 74, 98, 62, INK, INK)
label(841, 112, "SwiGLU", WHITE, 19, True)
arrow(752, 111, 792, 111, ROUTED)
for path in ("M281 136 V203", "M281 203 H841"):
    draw("path", d=path, fill="none", stroke=SHARED, stroke_width=2)
arrow(841, 203, 841, 136, SHARED)
label(561, 191, "Gate values stay in registers", SHARED, 17, True)
save("shared-wave-reduction.svg")

# Data used to quantize the first 32 columns of six SwiGLU rows.
svg = canvas(352, "Two workgroups supply 16 columns each for row-wise MXFP8 quantization")
box(10, 10, 880, 99, PALE, INK)
label(450, 35, "Global memory (HBM)", INK, 18, True)
box(24, 47, 438, 48, WHITE, SHARED)
label(243, 77, "Mailbox     |     Columns 0-15 and tags", SHARED, 17, True)
box(482, 47, 394, 48, WHITE, ROUTER)
label(679, 77, "MXFP8 for down     |     [6, 32] + 6 scales", ROUTER, 17, True)

box(10, 168, 249, 172, MINT, SHARED)
box(277, 168, 613, 172, SKY, ROUTED)
label(134, 197, "Workgroup A on one CU", SHARED, 17, True)
label(583, 197, "Workgroup B on another CU", ROUTED, 17, True)
arrow(134, 168, 134, 95, SHARED)
label(174, 144, "Write", SHARED, 16, True)
arrow(378, 95, 378, 168, SHARED)
label(480, 144, "Read when ready", SHARED, 16, True)
arrow(780, 168, 780, 95, ROUTER)
label(742, 144, "Store", ROUTER, 16, True)

for x, title, cols, color in [
    (54, "SwiGLU output", "Columns 0-15", SHARED),
    (298, "From A", "Columns 0-15", SHARED),
    (458, "From B's LDS", "Columns 16-31", ROUTED),
]:
    label(x+80, 228, title, color, 16, True)
    draw("rect", x=x, y=240, width=160, height=60, fill=color)
    grid = [f"M{x+i} 240v60" for i in range(0, 161, 10)]
    grid.extend(f"M{x} {240+i}h160" for i in range(10, 60, 10))
    draw("path", d=" ".join(grid), stroke=WHITE, stroke_width=1)
    label(x+80, 323, cols, color, 16)
arrow(624, 270, 680, 270, ROUTER)
box(680, 222, 192, 96, SAND, ROUTER)
label(776, 248, "Quantize each row", ROUTER, 17, True)
label(776, 274, "32 FP8 values", size=16)
label(776, 298, "1 shared scale", size=16)
save("shared-mxfp8.svg")

# The connector between the launches may include extra kernels.
svg = canvas(334, "One decoder layer on a TP4 rank")
label(450, 27, "From the previous layer: residuals, MoE output and mixing coefficients", size=17)
for y, name, color, tint in [(46, "K1", ROUTED, SKY), (210, "K2", SHARED, MINT)]:
    box(14, y, 872, 78, tint, color)
    label(58, y+46, name, color, 22, True)
node(108, 54, 209, "Attention seam", "Update and normalize", ROUTED, WHITE)
node(359, 54, 182, "QKV projection", "16 query heads", ROUTED, WHITE)
node(583, 54, 278, "RoPE and KV cache write", "Pass the query to K2", ROUTED, WHITE)
for a, b in [(317, 359), (541, 583)]:
    arrow(a, 85, b, 85, ROUTED)
draw("path", d="M722 116 V167 H686", fill="none", stroke=INK, stroke_width=2)
arrow(686, 167, 648, 167)
draw("path", d="M276 167 H208", fill="none", stroke=INK, stroke_width=2)
arrow(208, 167, 208, 218)
box(276, 144, 372, 46, SAND, ROUTER)
label(462, 173, "Optional KV compression or selection", ROUTER, 17, True)
node(108, 218, 164, "Attention", "Then O-proj", SHARED, WHITE)
node(300, 218, 124, "All-Reduce", "Attention sum", INK, WHITE)
node(452, 218, 118, "FFN seam", "MoE input", SHARED, WHITE)
node(598, 218, 126, "MoE", "Expert outputs", SHARED, WHITE)
node(752, 218, 122, "All-Reduce", "MoE sum", INK, WHITE)
for a, b in [(272, 300), (424, 452), (570, 598), (724, 752)]:
    arrow(a, 249, b, 249, SHARED)
label(450, 319, "To the next layer: updated residuals, MoE output and new coefficients", size=17)
save("layer-launches.svg")

# Only show the values B reads from A. Both groups also store their own tile.
svg = canvas(356, "M48: two tasks reuse local storage but write different output coordinates")
for y, name, color in [(61, "Workgroup A", SHARED), (182, "HBM", ROUTER), (303, "Workgroup B", ROUTED)]:
    label(80, y, name, color, 18, True)
for x, task in [(166, 0), (586, 256)]:
    row, col = divmod(task, 36)
    row, col = row * 6, col * 16
    mid = x + 146
    node(x, 24, 292, f"Task {task}", f"Columns {col}-{col+15}", SHARED, MINT)
    arrow(mid, 86, mid, 145, SHARED)
    label(mid+42, 121, "Write", SHARED, 16, True)
    node(x, 145, 292, f"Rows {row}-{row+5}", f"Columns {col}-{col+15}", ROUTER, SAND)
    arrow(mid, 207, mid, 266, ROUTED)
    label(mid+42, 242, "Read", ROUTED, 16, True)
    node(x, 266, 292, f"Task {task+1}   |   Columns {col+16}-{col+31}",
         f"Quantize columns {col}-{col+31}", ROUTED, SKY)
for y, color in [(55, SHARED), (297, ROUTED)]:
    arrow(458, y, 586, y, color)
    label(522, y-12, "Reuse LDS", color, 16, True)
save("shared-two-passes.svg")

# Show one legal ordering. Box widths do not encode measured durations.
svg = canvas(282, "Two ranks exchanging partial sums in alternating peer buffers")
for x, title, color in [(245, "Round e", ROUTED), (505, "Round e + 1", SHARED),
                        (765, "Round e + 2", ROUTED)]:
    label(x, 30, title, color, 18, True)
for y, rank in [(51, "Rank 0"), (191, "Rank 1")]:
    label(59, y+37, rank, size=18, bold=True)
    arrow(361, y+31, 389, y+31)
node(129, 51, 232, "Buffer A", "Read complete", ROUTED, SKY)
node(129, 191, 232, "Buffer A", "Finish reading A", ROUTED, SKY)
node(389, 51, 232, "Buffer B", "Wait for rank 1", SHARED, MINT)
node(389, 191, 232, "Buffer B", "Publish partial sum", SHARED, MINT)
arrow(505, 191, 505, 113, ROUTER, True)
label(606, 158, "Partial sum ready", ROUTER, 16, True)
arrow(621, 82, 649, 82)
node(649, 51, 232, "Reuse buffer A", "After round e + 1", ROUTED, SKY)
save("peer-buffers.svg")

# One column is one token. Each lane holds four consecutive rows of that column.
svg = canvas(328, "One 16 x 16 MFMA output tile: lane IDs and LDS writes")
label(512, 28, "Lane IDs by token column in one MFMA output tile", size=18, bold=True)
label(82, 62, "Weight rows", bold=True)
for col in range(16):
    x = 145 + col * 46
    keep = col < 6
    ink, fill = (SHARED, MINT) if keep else ("#50657a", PALE)
    label(x+22, 62, str(col), ink, 16, True)
    for row in range(4):
        y = 76 + row * 45
        if col == 0:
            label(82, y+27, f"{4*row} - {4*row+3}")
        draw("rect", x=x, y=y, width=44, height=43, rx=4, fill=fill)
        label(x+22, y+28, str(16*row+col), ink, 18, keep)
box(145, 268, 274, 44, MINT, SHARED)
label(282, 296, "Store 24 lanes x 4 FP32", SHARED, 17, True)
box(424, 268, 455, 44, PALE, INK)
label(651, 296, "Skip the other 40 lanes", INK, 17, True)
save("mfma-lanes.svg")


svg = canvas(336, "Down on one rank: one task follows 16 columns through all active experts")
label(450, 28, "One TP4 rank   /   5120 output columns   /   320 down tasks", size=19, bold=True)
box(426, 43, 129, 281, SAND, ROUTER)
label(180, 81, "MXFP8 in HBM", bold=True)
label(320, 81, "Down weights", bold=True)
for j, x in [(0, 490), (1, 627), (319, 815)]:
    ink = ROUTER if j == 0 else INK
    label(x, 69, f"Task {j}", ink, 17, True)
    label(x, 90, f"Cols {16*j}-{16*j+15}", ink, 15)
for y, name, rows, color, fill in [
        (102, "Shared", "M", SHARED, MINT),
        (152, "Routed A", "7", ROUTED, SKY),
        (202, "Routed B", "2", ROUTED, SKY)]:
    label(62, y+26, name, color, 17, True)
    for x, w, value in [(180, 116, f"[{rows}, 576]"), (320, 116, "[576, 5120]")]:
        box(x-w//2, y, w, 40, fill, color)
        label(x, y+26, value, color, 17, True)
    label(250, y+26, "x", size=18, bold=True)
    arrow(386, y+20, 417, y+20)
    for x in (490, 627, 815):
        box(x-54, y, 108, 40, fill, color)
        label(x, y+26, f"[{rows}, 16]", color, 17, True)
    label(721, y+26, "...", size=19, bold=True)
label(180, 261, "...", size=18, bold=True)
label(320, 261, "...", size=18, bold=True)
label(180, 293, "Output per task on this rank", size=17, bold=True)
label(180, 315, "M rows in total, written in batches")
arrow(343, 298, 409, 298)
for x in (490, 627, 815):
    arrow(x, 247, x, 273, ROUTER if x == 490 else INK)
    box(x-54, 277, 108, 39, PALE, INK)
    label(x, 303, "[M, 16]", size=17, bold=True)
label(721, 303, "...", size=19, bold=True)
save("down-columns.svg")


svg = canvas(375, "Token 4: combine seven vectors in LDS and send one partial sum to every rank")
label(450, 28, "Token 4   /   Columns 0-15   /   16 values per box", size=19, bold=True)
for x, title, size, color in [
        (249, "Weighted routed results in LDS", "[6M, 16] per task", ROUTED),
        (580, "Shared in LDS", "[M, 16] per task", SHARED),
        (790, "Temporary LDS", "Up to 6 rows x 16", INK)]:
    label(x, 63, title, color, 17, True)
    label(x, 87, size, color)
for k in range(6):
    x = 17 + k*78
    box(x, 103, 73, 44, SKY, ROUTED)
    label(x+36, 131, f"Pick {k}", ROUTED, 16, True)
label(249, 173, "Add from left to right in top-6 order", ROUTED)
label(504, 132, "+", size=23, bold=True)
box(524, 103, 112, 44, MINT, SHARED)
label(580, 131, "Shared", SHARED, 17, True)
arrow(649, 125, 690, 125)
box(700, 103, 179, 44, PALE, INK)
label(789, 131, "Rank partial sum", size=17, bold=True)
arrow(789, 149, 789, 207)
box(17, 210, 862, 148, PALE, INK)
label(450, 239, "Write the same 16 values to all four peer buffers in HBM", size=18, bold=True)
for rank in range(4):
    x = 36 + rank*210
    box(x, 255, 196, 82, WHITE, INK)
    label(x+98, 285, f"Rank {rank}", size=17, bold=True)
    label(x+98, 314, "16 BF16 values")
save("down-combine.svg")


svg = canvas(329, "Gate and up share X. Interleaving puts each pair in adjacent columns.")
projections = [("Gate", "G", SHARED, MINT), ("Up", "U", ROUTED, SKY)]
for x, title in [(94, "Input"), (374, "Weights  [5120, 1152]"), (735, "Output  [R, 1152]")]:
    label(x, 27, title, size=18, bold=True)
node(18, 64, 152, "Rows of X", "[R, 5120]")
label(199, 102, "x", size=23, bold=True)
label(555, 103, "=", size=23, bold=True)
for j, (name, _, color, tint) in enumerate(projections):
    x = 226 + 150*j
    box(x, 42, 145, 106, tint, color)
    label(x+72, 88, name + " weights", color, 17, True)
    label(x+72, 114, "[5120, 576]")
    node(x+361, 64, 145, name, "[R, 576]", color, tint)

for interleaved, title, columns in [
    (False, "Concatenated", [0, 1, None, 574, 575, 576, 577, None, 1150, 1151]),
    (True, "Interleaved", [0, 1, 2, 3, None, None, 1148, 1149, 1150, 1151]),
]:
    y = 252 if interleaved else 172
    label(87, y+26, title, size=16, bold=True)
    label(87, y+61, "Column index", size=15)
    for j, col in enumerate(columns):
        x = 173 + 71*j
        if col is None:
            if columns[j-1] is not None:
                label(x + (68 if columns[j+1] is None else 33), y+24, "...", size=19)
            continue
        part, channel = (col % 2, col // 2) if interleaved else divmod(col, 576)
        _, letter, color, tint = projections[part]
        box(x, y, 66, 39, tint, color)
        label(x+33, y+26, f"{letter}{channel}", color, 17, True)
        label(x+33, y+61, str(col), size=15)
save("routed-weights.svg")


svg = canvas(443, "Routed gate and up: one task per interleaved tile, eight waves per task")
label(450, 28, "One expert   /   7 rows x 1152 interleaved columns   /   18 tasks",
      size=19, bold=True)
for j in range(9):
    x = 143 + 83*j
    label(x+38, 61, f"{128*j}-{128*j+127}", size=14, bold=True)
    box(x, 72, 76, 55, ROUTED if j == 0 else SKY, ROUTED)
    box(x, 133, 76, 27, SKY, ROUTED)
label(72, 61, "Columns", bold=True)
label(72, 105, "Rows 0-5", bold=True)
label(72, 152, "Row 6", bold=True)
label(181, 105, "6 x 128", WHITE, 17, True)
label(181, 152, "1 x 128", ROUTED, 15, True)
label(450, 194, "One workgroup   /   128 columns = 64 gate and up pairs", ROUTED, 19, True)
label(72, 230, "Columns", bold=True)
label(72, 272, "K  0-2559", bold=True)
label(72, 323, "K  2560-5119", bold=True)
label(72, 391, "LDS", bold=True)
label(72, 413, "reduction", bold=True)
for j, wave in enumerate((0, 1, 4, 5)):
    x = 143 + 187*j
    label(x+89, 230, f"{32*j}-{32*j+31}", ROUTED, 17, True)
    for half in range(2):
        y = 245 + 51*half
        box(x, y, 178, 42, SKY, ROUTED)
        label(x+89, y+27, f"Wave {wave+2*half}", ROUTED, 17, True)
    arrow(x+89, 339, x+89, 364, ROUTED)
    box(x, 367, 178, 56, PALE, INK)
    label(x+89, 389, f"Wave {wave} + wave {wave+2}", size=16, bold=True)
    label(x+89, 412, f"6 x 32   /   Pairs {16*j}-{16*j+15}", size=15)
save("routed-gate-up.svg")


svg = canvas(311, "Wave 0: two FP8 MFMAs share one 32-element slice of K")
label(450, 27, "Wave 0   /   32 weight columns in one slice of K", size=19, bold=True)
box(130, 43, 640, 44, PALE, INK)
label(450, 71, "Same activation tile for both instructions    [6, 32] padded to [16, 32]",
      size=17, bold=True)
for h in range(2):
    x = 18 + 440*h
    mid = x+212
    arrow(mid, 88, mid, 112)
    label(mid, 134, f"MFMA {h}    /    Weight columns {16*h}-{16*h+15}", size=17, bold=True)
    for i in range(8):
        left = x + 53*i
        label(left+25, 160, str(8*h+i), size=16, bold=True)
        for j, (_, letter, color, tint) in enumerate(projections):
            pos = left + 25*j
            draw("rect", x=pos, y=170, width=24, height=39, rx=4, fill=tint,
                 stroke=color, stroke_width=1)
            label(pos+12, 196, letter, color, 16, True)
    arrow(mid, 213, mid, 235)
    box(x, 238, 422, 58, PALE, INK)
    label(mid, 261, "[16, 32] x [32, 16]  ->  [16, 16]", size=17, bold=True)
    label(mid, 284, f"Partial sums for pairs {8*h}-{8*h+7}")
save("routed-mfma.svg")


svg = canvas(258, "Seam dependencies for one token: two independent tasks read 160 slices")
label(145, 29, "Each of 160 workgroups", size=18, bold=True)
label(467, 29, "Per group", size=18, bold=True)
label(752, 29, "Across all 160 groups", size=18, bold=True)
box(19, 52, 252, 176, PALE, INK)
label(145, 92, "Update residuals", size=19, bold=True)
label(145, 132, "4 streams x 32 columns", size=17)
label(145, 158, "128 values per token", size=17)
label(145, 198, "One token", size=16)
for y, lines, color, tint in [
        (52, ("Mix 4 streams", "32 values", "RMSNorm", "160 x 32 = 5120 values"), SHARED, MINT),
        (166, ("Project and sum squares", "24 partial sums + 1 sum", "Compute 24 coefficients",
               "160 x (24 + 1) values"), ROUTED, SKY)]:
    arrow(272, y+31, 333, y+31, color)
    node(337, y, 256, *lines[:2], color, tint)
    arrow(594, y+31, 631, y+31, color)
    node(635, y, 246, *lines[2:], color, tint)
save("seam-dependencies.svg")


svg = canvas(306, "Pick 26 keeps its identity across two different layouts")
label(450, 28, "One routing choice in two orders", size=19, bold=True)
label(109, 70, "Token 4", ROUTER, 18, True)
label(109, 93, "In top-6 order")
for k in range(6):
    x = 214 + 111*k
    color, tint = (ROUTER, SAND) if k == 2 else (INK, PALE)
    box(x, 46, 102, 60, tint, color)
    label(x+51, 68, f"Pick {k}", color, 15)
    label(x+51, 94, f"ID {24+k}", color, 18, True)
arrow(487, 108, 487, 148, ROUTER)
label(657, 133, "Pick 2 selects expert 7", ROUTER, 16, True)
label(109, 174, "Expert 7", ROUTED, 18, True)
label(109, 197, "In token order")
for i, t in enumerate((1, 4, 6)):
    x = 214 + 186*i
    color, tint = (ROUTER, SAND) if i == 1 else (ROUTED, SKY)
    box(x, 151, 174, 59, tint, color)
    label(x+87, 174, f"Token {t}", color, 16, True)
    label(x+87, 198, ("First", "Second: ID 26", "Third")[i], color)
arrow(487, 211, 487, 239, ROUTER)
box(20, 241, 860, 50, PALE, INK)
label(234, 272, "Gate / up reads row 4 of X", ROUTED, 17, True)
label(674, 272, "Down writes token 4, pick 2", ROUTED, 17, True)
save("route-order.svg")


svg = canvas(277, "LDS reuse within one workgroup, for M96")
label(450, 29, "One workgroup in the MoE   /   Read each row from left to right",
      size=18, bold=True)
for i, name in enumerate(["Router", "Shared gate / up", "Build route table",
                          "Routed gate / up", "Down"]):
    label(242 + i*143, 68, name, size=16, bold=True)
for i, (name, color, tint, cells) in enumerate([
    ("Reduction", ROUTED, SKY,
     [(0, 1, "Router"), (1, 1, "Gate, then up"), (2, 1, "Sorting"),
      (3, 1, "Gate and up"), (4, 1, "Shared down")]),
    ("Inputs / results", SHARED, MINT,
     [(1, 1, "Shared X"), (3, 1, "Routed X"), (4, 1, "Input + 2 slots")]),
    ("Route table", ROUTER, SAND,
     [(2, 1, "Write"), (3, 2, "Read the same table")])
]):
    y = 80 + 57*i
    label(85, y+28, name, color, 17, True)
    for start, count, caption in cells:
        x, w = 174 + start*143, 143*count-7
        box(x, y, w, 44, tint, color)
        label(x+w//2, y+28, caption, color, 16, True)
label(450, 263, "Each row reserves its largest buffer. Different rows use separate LDS addresses.", size=16)
save("moe-lds-reuse.svg")
