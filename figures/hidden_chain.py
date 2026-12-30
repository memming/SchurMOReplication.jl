"""One continuous scene. From the repository root, run make -C figures movie."""

import numpy as np
from film import FigureScene, caption, label, title
from manim import *
from palette import GRID, INK, LINK, LINK_LIGHT, LINK_TEXT, MUTED, OUTSIDE, PAPER, SELF, SELF_LIGHT
from visuals import FACET, load_chain, percentage, roles, sides


def grid(n):
    field = Square(side_length=4.14, fill_color=PAPER, fill_opacity=1, stroke_width=0)
    lines = VGroup()
    for k in range(n + 1):
        for direction in (RIGHT, DOWN):
            start = field.get_corner(UL) + k * field.width / n * direction
            end = start + field.width * (RIGHT + DOWN - direction)
            lines.add(Line(start, end, color=GRID, stroke_width=1.25))
    return VGroup(field, lines)


def tile(color, size):
    if color == OUTSIDE:
        return Square(side_length=size, fill_color=color, fill_opacity=1, stroke_width=0)
    # Keep the outline and central seam inside the measured area at every size.
    border = Square(side_length=size, fill_color=INK, fill_opacity=1, stroke_width=0)
    light = SELF_LIGHT if color == SELF else LINK_LIGHT
    facet = Polygon(*(size * FACET), fill_color=light, fill_opacity=1, stroke_width=0)
    return VGroup(border, facet, facet.copy().rotate(PI, about_point=ORIGIN).set_fill(color))


def penalty(pitch, cross=False):
    offset = 0.18 * pitch
    slash = Line(offset * DL, offset * UR, color=OUTSIDE, stroke_width=3.2)
    if cross:
        return VGroup(slash, slash.copy().rotate(PI / 2))
    return slash


def key(shape, text):
    return VGroup(shape, label(text)).arrange(RIGHT, buff=0.17)


class HiddenChain(FigureScene):
    def construct(self):
        data = load_chain()
        A, history = data["input"], data["iterate"]
        n = len(A)
        left = grid(n).to_edge(LEFT, buff=0.61).shift(0.10 * DOWN)
        right = grid(n).to_edge(RIGHT, buff=0.61).match_y(left)
        pitch = left.width / n
        colors = roles(n)
        limit = max(abs(A).max(), abs(history).max())

        def center(board, i, j):
            return board.get_corner(UL) + pitch * ((i + 0.5) * DOWN + (j + 0.5) * RIGHT)

        def weights(board, values):
            return VGroup(
                *[
                    tile(colors[i, j], pitch * size).move_to(center(board, i, j))
                    for (i, j), size in np.ndenumerate(sides(values, limit))
                ]
            )

        # A stays put as the viewer learns to read one lower-diagonal link.
        question = title("Where is the chain in this dense matrix?")
        input_name = label("Synthetic input A", 29, weight=BOLD).next_to(left, UP, buff=0.27)
        target_name = label("Chain pattern", 29, weight=BOLD).next_to(right, UP, buff=0.27)
        input_marks = weights(left, A)
        legend = VGroup(
            key(tile(SELF, 0.26), "Self"),
            key(tile(LINK, 0.26), "One step forward"),
            key(tile(OUTSIDE, 0.26), "Off chain"),
        )
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.4).match_y(left)
        intro = caption("Square area shows weight magnitude in the input.")
        diagonal = VGroup(
            *[tile(SELF, pitch * 0.91).move_to(center(right, i, i)) for i in range(n)]
        )
        links = VGroup(
            *[tile(LINK, pitch * 0.91).move_to(center(right, j + 1, j)) for j in range(n - 1)]
        )
        self.add(question, input_name, left, input_marks, right, target_name, intro, legend)
        self.play(LaggedStart(*map(GrowFromCenter, diagonal), lag_ratio=0.10), run_time=1.2)
        self.play(LaggedStart(*map(GrowFromCenter, links), lag_ratio=0.12), run_time=1.3)
        self.wait(1)
        row, col = np.argwhere(colors == LINK)[0] + 1
        example = caption(
            f"Row {row}, column {col} carries the link from mode {col} to mode {row}."
        )
        self.play(FadeOut(intro), run_time=0.3)
        self.play(
            FadeIn(example),
            Circumscribe(links[0], color=INK, buff=0.035, stroke_width=4, time_width=0.9),
            run_time=1.6,
        )
        self.wait(1.3)

        # The two complementary penalties leave the blue and teal cells free.
        penalties = title("Two penalties for a chain with real eigenvalues")
        above = VGroup()
        jumps = VGroup()
        for i, j in np.ndindex(n, n):
            if i < j:
                above.add(penalty(pitch).move_to(center(right, i, j)))
            elif i > j + 1:
                jumps.add(penalty(pitch, cross=True).move_to(center(right, i, j)))
        schur = key(penalty(0.62), "Schur term")
        mask = key(penalty(0.62, cross=True), "Chain mask")
        equal = VGroup(
            label("Equal weights", 24, MUTED),
            MathTex(rf"\lambda = {data['weight']}", font_size=34, color=INK),
        )
        equal.arrange(DOWN, buff=0.12)
        VGroup(schur, mask, equal).arrange(DOWN, buff=0.46).match_y(right)
        upper_note = caption("The Schur term penalizes everything above the diagonal.")
        lower_note = caption("The chain mask penalizes forward jumps of two or more steps.")
        self.play(FadeOut(question, legend, example), run_time=0.35)
        self.play(
            FadeIn(penalties, upper_note, schur),
            LaggedStart(*map(FadeIn, above), lag_ratio=0.03),
            run_time=1.45,
        )
        self.wait(1.6)
        self.play(FadeOut(upper_note), run_time=0.3)
        self.play(
            FadeIn(lower_note, mask, equal),
            LaggedStart(*map(FadeIn, jumps), lag_ratio=0.03),
            run_time=1.45,
        )
        self.wait(1.75)

        # Use the same integer iterate for the matrix and both live readouts.
        rotate = title("SchurMO rotates the basis Q while A stays fixed")
        mode_name = label("Mode weights T", 29, weight=BOLD).next_to(right, UP, buff=0.27)
        restart = caption(
            f"Follow the run with the lowest final loss among {data['starts']} starts."
        )
        formula = MathTex(r"T = Q^\top A Q", color=INK, font_size=42)
        orthogonal = MathTex(r"Q^\top Q = I", color=MUTED, font_size=32)
        equations = VGroup(formula, orthogonal).arrange(DOWN, buff=0.18)
        iteration = Integer(0, color=INK, font_size=32, edge_to_fix=ORIGIN)
        step = VGroup(label("Step", 25, MUTED), iteration).arrange(RIGHT, buff=0.35)
        metric = label("Off-chain energy", 25, MUTED)
        value = label(percentage(data["outside"][0]), 39, OUTSIDE, BOLD)
        readout = VGroup(metric, value).arrange(DOWN, buff=0.18)
        VGroup(equations, step, readout).arrange(DOWN, buff=0.51).match_y(right)
        current = weights(right, history[0])
        # Keep the readouts in the moving group so Cairo never caches them as background.
        live = VGroup(current, step, readout)
        self.play(
            FadeOut(
                penalties,
                lower_note,
                mask,
                schur,
                equal,
                above,
                jumps,
                diagonal,
                links,
                target_name,
            ),
            run_time=0.45,
        )
        self.play(FadeIn(rotate, mode_name, restart, equations), FadeIn(live), run_time=0.8)
        self.wait(1.6)
        energy = caption("What fraction of the total squared weight lies off the chain?")
        self.play(FadeOut(restart), run_time=0.3)
        self.play(FadeIn(energy), run_time=0.45)

        index = ValueTracker(0)
        centers = [mark.get_center() for mark in current]
        # Scale the contour and both facets from the same unscaled template.
        templates = {
            color: [part.points for part in tile(color, pitch).family_members_with_points()]
            for color in (SELF, LINK, OUTSIDE)
        }
        anchor = value.get_center()
        previous = -1

        def update_fit(group):
            nonlocal previous
            k = round(index.get_value())
            if k == previous:
                return
            previous = k
            for mark, pos, size, color in zip(
                group[0], centers, sides(history[k], limit).flat, colors.flat, strict=True
            ):
                for part, unit in zip(
                    mark.family_members_with_points(), templates[color], strict=True
                ):
                    part.set_points(unit * size + pos)
            iteration.set_value(k)
            value.become(label(percentage(data["outside"][k]), 39, OUTSIDE, BOLD).move_to(anchor))

        live.add_updater(update_fit)
        # Spend time on the first changes, then accelerate through convergence.
        self.play(index.animate.set_value(len(history) - 1), rate_func=lambda t: t**3, run_time=8)
        live.clear_updaters()
        self.wait(1.6)

        # Read the first three columns as signed patterns in the input space.
        meaning = title("Each mode combines the original variables")
        bars_note = caption(f"Each column has {n} weights. Downward bars are negative.")
        takeaway = caption("A link between activity patterns cannot identify a synapse.")
        patterns = VGroup()
        for j, column in enumerate(data["basis"][-1, :, :3].T):
            axis = Line(LEFT, RIGHT, stroke_width=2, color=MUTED)
            bars = VGroup()
            for i, coefficient in enumerate(column):
                base = axis.point_from_proportion((i + 0.5) / n)
                bar = Rectangle(
                    width=1.5 / n,
                    height=abs(coefficient) * 1.75,
                    fill_color=INK,
                    fill_opacity=1,
                    stroke_width=0,
                )
                bars.add(bar.move_to(base + UP * coefficient * 1.75 / 2))
            tag = label(f"Mode {j + 1}", 25).next_to(axis, DOWN, buff=1.35)
            patterns.add(VGroup(axis, bars, tag))
        patterns.arrange(RIGHT, buff=1.02).to_edge(LEFT, buff=0.55)
        header = (
            label("First three columns of Q", 29, weight=BOLD).match_y(mode_name).match_x(patterns)
        )
        for pattern in patterns:
            pattern.shift((right.get_y() - pattern[0].get_y()) * UP)
        self.play(
            FadeOut(rotate, input_marks, left, input_name, energy, equations, step, readout),
            run_time=0.5,
        )
        self.play(FadeIn(meaning, bars_note, header), run_time=0.6)
        self.play(FadeIn(patterns[0]), run_time=0.65)
        for j in range(len(patterns) - 1):
            arrow = Arrow(
                patterns[j][0].get_right(),
                patterns[j + 1][0].get_left(),
                color=LINK_TEXT,
                stroke_width=4.5,
                tip_length=0.18,
                buff=0.1,
            )
            highlight = Square(side_length=pitch * 0.96, color=LINK_TEXT, stroke_width=4)
            highlight.move_to(center(right, j + 1, j))
            entry = MathTex(rf"T_{{{j + 2},{j + 1}}}", font_size=26, color=LINK_TEXT)
            entry.next_to(arrow, UP, buff=0.13)
            self.play(
                Create(highlight), GrowArrow(arrow), FadeIn(entry, patterns[j + 1]), run_time=1.15
            )
            self.wait(0.6)
        self.play(FadeOut(bars_note), run_time=0.3)
        self.play(FadeIn(takeaway), run_time=0.5)
        self.wait(2.6)
