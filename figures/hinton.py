"""Hinton diagrams for the two README films."""

import numpy as np
from manim import *
from palette import GRID, INK, LINK, LINK_LIGHT, OUTSIDE, PAPER, SELF, SELF_LIGHT
from visuals import FACET, roles, sides


def grid(n, side=4.14, rule=1.25):
    field = Square(side_length=side, fill_color=PAPER, fill_opacity=1, stroke_width=0)
    lines = VGroup()
    for k in range(n + 1):
        for direction in (RIGHT, DOWN):
            start = field.get_corner(UL) + k * field.width / n * direction
            end = start + field.width * (RIGHT + DOWN - direction)
            lines.add(Line(start, end, color=GRID, stroke_width=rule))
    return VGroup(field, lines)


def tile(color, size):
    if color == OUTSIDE:
        return Square(side_length=size, fill_color=color, fill_opacity=1, stroke_width=0)
    # Keep the outline and central seam inside the measured area at every size.
    border = Square(side_length=size, fill_color=INK, fill_opacity=1, stroke_width=0)
    light = SELF_LIGHT if color == SELF else LINK_LIGHT
    facet = Polygon(*(size * FACET), fill_color=light, fill_opacity=1, stroke_width=0)
    return VGroup(border, facet, facet.copy().rotate(PI, about_point=ORIGIN).set_fill(color))


def cell(board, pitch, i, j):
    return board.get_corner(UL) + pitch * ((i + 0.5) * DOWN + (j + 0.5) * RIGHT)


class Weights(VGroup):
    def __init__(self, board, values, limit):
        n = len(values)
        pitch = board.width / n
        self.limit = limit
        self.colors = roles(n)
        self.centers = [cell(board, pitch, i, j) for i, j in np.ndindex(n, n)]
        # Scale the contour and both facets from the same unscaled template.
        self.templates = {
            color: [part.points for part in tile(color, pitch).family_members_with_points()]
            for color in (SELF, LINK, OUTSIDE)
        }
        super().__init__(*[tile(color, pitch) for color in self.colors.flat])
        self.set_values(values)

    def set_values(self, values):
        sizes = sides(values, self.limit)
        for mark, pos, size, color in zip(
            self, self.centers, sizes.flat, self.colors.flat, strict=True
        ):
            for part, unit in zip(
                mark.family_members_with_points(), self.templates[color], strict=True
            ):
                part.set_points(unit * size + pos)
