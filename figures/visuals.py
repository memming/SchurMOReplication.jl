"""Shared matrix layout, colors and labels for TikZ and Manim."""

import tomllib
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parents[1] / ".tmp" / "build"
PAPER, INK, MUTED = "#F6F5F0", "#162437", "#49596B"
GRID, CELL = "#DDE1E1", "#FFFFFF"
SELF, NEXT, OUTSIDE = "#3C4B84", "#007974", "#B34125"


def load_chain():
    with (BUILD / "chain.toml").open("rb") as stream:
        return {
            k: np.array(v) if isinstance(v, list) else v for k, v in tomllib.load(stream).items()
        }


def roles(n):
    row, col = np.indices((n, n))
    return np.select([row == col, row == col + 1], [SELF, NEXT], default=OUTSIDE)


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
        "cell": CELL,
        "selfterm": SELF,
        "successor": NEXT,
        "outside": OUTSIDE,
    }
    names = {code: name for name, code in palette.items()}
    lines = [rf"\definecolor{{{name}}}{{HTML}}{{{code[1:]}}}" for name, code in palette.items()]
    lines += [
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
        mask = data[key]
        for (i, j), penalized in np.ndenumerate(mask):
            if penalized:
                kind = "motif"
            elif i < j and key != "split":
                kind = "schur"
            else:
                kind = "free"
            lines.append(rf"\maskcell{{{j}}}{{{i}}}{{{kind}}}")
        lines.append("}")
    (BUILD / "drawings.tex").write_text("\n".join(lines) + "\n", encoding="ascii")
