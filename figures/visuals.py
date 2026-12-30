"""Shared matrix layout, colors and labels for TikZ and Manim."""

import tomllib
from pathlib import Path

import numpy as np
from palette import (
    GRID,
    INK,
    LINK,
    LINK_LIGHT,
    LINK_TEXT,
    MUTED,
    OUTSIDE,
    PAPER,
    SELF,
    SELF_LIGHT,
    SELF_TEXT,
)

BUILD = Path(__file__).resolve().parents[1] / ".tmp" / "build"
TURN = -45  # Degrees in the separate two-mode illustration.
# Upper facet inside a unit square centered on the origin, with y pointing up.
# The two facets leave about 4% of the side length for both border and seam.
FACET = np.array([[-0.432, 0.46, 0], [0.46, 0.46, 0], [0.46, -0.432, 0]])


def load_chain():
    with (BUILD / "chain.toml").open("rb") as stream:
        return {
            k: np.array(v) if isinstance(v, list) else v for k, v in tomllib.load(stream).items()
        }


def rotation(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def reverse_mode_signs(q, t):
    # Reverse two columns so that the new basis still has determinant +1.
    signs = np.ones(len(q))
    signs[[0, 2]] = -1
    return q * signs, signs[:, None] * t * signs


def roles(n):
    row, col = np.indices((n, n))
    return np.select([row == col, row == col + 1], [SELF, LINK], default=OUTSIDE)


def motif_positions(data, key):
    """Partition a motif into self terms, free links and the two penalties."""
    mask = data[key].astype(bool)
    i, j = np.indices(mask.shape)
    schur = (i < j) & (key != "split")
    return np.select([mask, schur, i == j], ["motif", "schur", "selfterm"], default="linkterm")


def sides(matrix, limit):
    # Square area encodes absolute weight. Percentages use squared weights.
    return 0.90 * np.sqrt(np.abs(matrix) / limit)


def percentage(fraction):
    if fraction < 1e-5:
        return "<0.001%"
    digits = 1 if fraction >= 1e-3 else (2 if fraction >= 1e-4 else 3)
    return f"{100 * fraction:.{digits}f}%"


if __name__ == "__main__":
    data = load_chain()
    inputs = data["input"], data["schur"], data["iterate"][-1]
    n = len(inputs[0])
    palette = {
        "paper": PAPER,
        "ink": INK,
        "muted": MUTED,
        "gridline": GRID,
        "selfterm": SELF,
        "selftermlight": SELF_LIGHT,
        "selftext": SELF_TEXT,
        "linkterm": LINK,
        "linktermlight": LINK_LIGHT,
        "linktext": LINK_TEXT,
        "outside": OUTSIDE,
    }
    names = {code: name for name, code in palette.items()}
    lines = [rf"\definecolor{{{name}}}{{HTML}}{{{code[1:]}}}" for name, code in palette.items()]
    # TikZ uses the matrix convention with y pointing down.
    facet = " -- ".join(f"({x},{-y})" for x, y, _ in FACET)
    lines += [
        rf"\def\tilefacet{{{facet} -- cycle}}",
        rf"\def\modes{{{n}}}",
        rf"\def\weight{{{data['weight']}}}",
        rf"\def\starts{{{data['starts']}}}",
    ]
    colors = roles(n)
    limit = max(abs(a).max() for a in inputs)
    for name, matrix, share in zip(("Input", "Schur", "Fit"), inputs, data["shares"], strict=True):
        label = percentage(share).replace("<", r"$<$\,").replace("%", r"\%")
        lines.extend([rf"\def\{name}Share{{{label}}}", rf"\def\{name}Matrix{{%"])
        for (i, j), side in np.ndenumerate(sides(matrix, limit)):
            lines.append(rf"\markweight{{{j}}}{{{i}}}{{{side:.6f}}}{{{names[colors[i, j]]}}}")
        lines.append("}")
    for key in ("chain", "band", "split"):
        lines.append(rf"\def\{key}Mask{{%")
        positions = motif_positions(data, key)
        for (i, j), kind in np.ndenumerate(positions):
            lines.append(rf"\maskcell{{{j}}}{{{i}}}{{{kind}}}")
        lines.append("}")
        lines.append(rf"\def\{key}Graph{{%")
        # A link goes from column j to row i. Show reciprocal pairs only once.
        for i, j in np.argwhere(positions == "linkterm"):
            reciprocal = positions[j, i] == "linkterm"
            if reciprocal and i < j:
                continue
            bend = 0 if i == j + 1 else (43 if j % 2 == 0 else -43)
            tips = "bothways" if reciprocal else "oneway"
            lines.append(rf"\edge{{{j + 1}}}{{{i + 1}}}{{{bend}}}{{{tips}}}")
        lines.append("}")
    (BUILD / "drawings.tex").write_text("\n".join(lines) + "\n", encoding="ascii")
