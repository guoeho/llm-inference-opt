#!/usr/bin/env python3
"""Draw the two sublayers and the state carried around each of them."""
from pathlib import Path
from xml.etree import ElementTree as ET

WIDTH, HEIGHT = 760, 660
INK, BLUE, BROWN = "#172c42", "#155da0", "#96520d"
PAPER = "#ffffff"
svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                 viewBox=f"0 0 {WIDTH} {HEIGHT}", width=str(WIDTH), height=str(HEIGHT))
ET.SubElement(svg, "title").text = "DeepSeek-V4.1-Flash: one decoder layer on four ranks"
ET.SubElement(svg, "rect", width="100%", height="100%", fill=PAPER)


def draw(tag, **attrs):
    return ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def label(x, y, value, color=INK, size=14, bold=False):
    draw("text", x=x, y=y, fill=color, font_size=size, text_anchor="middle",
         font_family="Arial, Helvetica, sans-serif",
         font_weight=700 if bold else 400).text = value


def box(x, y, w, h, fill, color):
    draw("rect", x=x, y=y, width=w, height=h, rx=8, fill=fill, stroke=color)


def line(x, start, end, color):
    draw("line", x1=x, x2=x, y1=start, y2=end-6, stroke=color, stroke_width=2,
         stroke_dasharray="none" if color == INK else "6 4")
    draw("path", d=f"M{x-5} {end-9}h10l-5 9z", fill=color)


lanes = [(112, BLUE, "Residual", "[M, 4, 5120]"),
         (380, INK, "MoE output", "[M, 5120]"),
         (648, BROWN, "Mixing coefficients", "[M, 24]")]

for x, color, name, shape in lanes:
    label(x, 28, name, color, 16, True)
    label(x, 50, shape, color)
    line(x, 63, 90, color)

for y, name, sublayer, output in [(90, "Attention", "Attention", "Attention"),
                                    (348, "FFN", "MoE", "MoE")]:
    box(26, y, 708, 78, "#f3f7fb", "#8299af")
    label(380, y+27, name + " seam", size=17, bold=True)
    label(380, y+54, "Update the residual, then compute the input and the next coefficients")
    line(380, y+78, y+134, INK)
    box(279, y+95, 202, 22, PAPER, PAPER)
    label(380, y+111, "Input  [M, 5120]")
    box(254, y+134, 252, 66, "#e9f5f1", "#377766")
    label(380, y+161, sublayer, size=17, bold=True)
    label(380, y+184, "4 ranks + All-Reduce")
    line(380, y+200, y+258, INK)
    box(266, y+218, 228, 21, PAPER, PAPER)
    label(380, y+233, output + " output  [M, 5120]")
    for x, color, title in [(112, BLUE, "Updated residual"),
                            (648, BROWN, "Next coefficients")]:
        line(x, y+78, y+258, color)
        box(x-84, y+148, 168, 38, PAPER, PAPER)
        label(x, y+172, title, color, bold=True)

box(26, 606, 708, 40, "#f3f7fb", "#8299af")
label(380, 632, "Attention seam of the next layer", bold=True)
ET.indent(svg)
ET.ElementTree(svg).write(Path(__file__).with_name("blog1_layer_dataflow.svg"),
                          encoding="utf-8")
