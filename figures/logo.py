"""Generate the README wordmark with Abductype 1.0.3. See make logo."""

import xml.etree.ElementTree as ET
from pathlib import Path

from abductype import render
from abductype.config import CAP, INK, PALETTE
from abductype.fontbuild import glyph_shapes, kerning
from palette import LINK, LINK_LIGHT, SELF, SELF_LIGHT

shapes = glyph_shapes()
pairs, _ = kerning(shapes)
glyphs = {d["glyph"].char: d["glyph"] for d in shapes.values()}
# Keep the facets bright on charcoal and the dark Abductype outlines on white.
cool = dict(
    zip(
        PALETTE.values(),
        ("#DBE3F8", SELF_LIGHT, "#B3BFFF", "#9DAAFF", "#C9CFF1", "#70B8B8", "#EEF1FF"),
        strict=True,
    )
)
teal = dict(
    zip(
        PALETTE.values(),
        ("#DCF2EF", "#B6E9DA", "#91D6CB", "#61C5BC", "#D2F2E0", "#45BDAD", "#E9F9F6"),
        strict=True,
    )
)


def lettering(text, highlights):
    # Keep Abductype's facets and kerning. Trim its specimen margins.
    specimen = ET.fromstring(render.text(text, glyphs, pairs, pad=0))
    width = float(specimen.get("viewBox").split()[2])
    # Import just the glyph paths, leaving Abductype's paper rectangle out.
    paths = specimen.findall("{*}path")
    # Each letter ends with one outline path. Recolor only the glass panes.
    index = 0
    for path in paths:
        path.tag = "path"
        color = path.get("fill")
        if color == INK:
            index += 1
        elif text[index] in highlights:
            path.set("fill", highlights[text[index]][color])
    assert index == len(text)
    return width, paths


def logo():
    top = lettering("SCHURMO", {"M": teal, "O": teal})
    bottom = lettering("REPLICATION.JL", dict.fromkeys("REPLICATION.JL", cool))
    ratio = top[0] / bottom[0]
    gap = 48
    height = CAP + gap + CAP * ratio
    size = height / 3
    label = "SchurMOReplication.jl"
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        role="img",
        viewBox=f"-9 -9 {height + 90 + top[0] + 18:.3f} {height + 18:.3f}",
    )
    ET.SubElement(svg, "title").text = label
    ET.SubElement(
        svg, "desc"
    ).text = "A lower bidiagonal staircase. Lettering in Abductype by Memming Park."
    # Three diagonal tiles and two links, as in the fitted chain.
    facets = ET.SubElement(
        svg,
        "g",
        transform=f"scale({size / 100:.5f})",
        stroke=INK,
        **{"stroke-width": "4.5", "stroke-linejoin": "round"},
    )
    for k in range(5):
        row, col = (k + 1) // 2, k // 2
        tile = ET.SubElement(facets, "g", transform=f"translate({100 * col} {100 * row})")
        light, dark = (LINK_LIGHT, LINK) if k % 2 else (SELF_LIGHT, SELF)
        ET.SubElement(tile, "path", fill=light, d="M0 0 H100 V100 Z")
        ET.SubElement(tile, "path", fill=dark, d="M0 0 L100 100 H0 Z")
    for (_, paths), y, scale in [(top, 0, 1), (bottom, CAP + gap, ratio)]:
        line = ET.SubElement(
            svg, "g", transform=f"translate({height + 90:.3f} {y}) scale({scale:.6f})"
        )
        line.extend(paths)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


Path(__file__).with_name("logo.svg").write_text(logo() + "\n", encoding="ascii")
