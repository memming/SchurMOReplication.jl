"""One continuous two-axis demonstration. Run make -C figures rotation."""

import numpy as np
from film import FigureScene, caption, label, title
from hinton import Weights, grid
from manim import *
from palette import GRID, INK, LINK_TEXT, OUTSIDE, PAPER, SELF, SELF_LIGHT, SELF_TEXT
from visuals import TURN, load_chain, rotation


def network(board):
    """Show the two off-diagonal directions in the same order as the tiles."""
    middle = board.get_bottom() + 0.53 * DOWN
    nodes = VGroup()
    for i, side in enumerate((LEFT, RIGHT), start=1):
        dot = Circle(
            radius=0.26,
            color=SELF_TEXT,
            stroke_width=2.2,
            fill_color=SELF_LIGHT,
            fill_opacity=1,
        ).move_to(middle + 0.99 * side)
        nodes.add(VGroup(dot, label(str(i), 25, INK, BOLD).move_to(dot)))
    arrows = VGroup()
    for source, color in [(RIGHT, OUTSIDE), (LEFT, LINK_TEXT)]:
        offset = 0.13 * rotate_vector(source, PI / 2)
        arrows.add(
            Arrow(
                middle + 0.66 * source + offset,
                middle - 0.66 * source + offset,
                buff=0,
                path_arc=0.68,
                color=color,
                tip_length=0.17,
                stroke_width=4.5,
            )
        )
    return VGroup(nodes, arrows)


class RotateBasis(FigureScene):
    def construct(self):
        # A standalone two-mode example using the same coefficients as the README.
        pair = load_chain()["reference"][:2, :2]
        basis = rotation(TURN)
        A = basis @ pair @ basis.T
        limit = abs(pair).max()
        angle = ValueTracker(0)

        left = grid(2, side=3.78, rule=2.5).to_edge(LEFT, buff=0.54).shift(UP * 0.10)
        right = grid(2, side=left.width, rule=2.5).to_edge(RIGHT, buff=0.54).match_y(left)
        fixed = Weights(left, A, limit)
        moving = Weights(right, A, limit)
        original_links, links = network(left), network(right)
        heading = title("Can a rotation reveal a one-way link?")
        names = VGroup(
            MathTex(r"A", font_size=43, color=INK).match_x(left),
            MathTex(r"Q = [q_1\ q_2]", font_size=41, color=SELF_TEXT),
            MathTex(r"T = Q^\top A Q", font_size=41, color=INK).match_x(right),
        ).set_y(2.48)

        # The arrows are the columns of Q. The pale axes stay fixed for reference.
        origin = left.get_y() * UP
        radius = left.width / 2
        circle = Circle(radius=radius, color=GRID, stroke_width=2.8).move_to(origin)
        axes = VGroup(
            *[
                Line(origin - radius * u, origin + radius * u, color=GRID, stroke_width=2)
                for u in (RIGHT, UP)
            ]
        )
        labels = [MathTex(rf"q_{i}", color=SELF_TEXT, font_size=42) for i in (1, 2)]
        image_label = MathTex(r"Aq_2", color=INK, font_size=39)
        for tag in [*labels, image_label]:
            tag.add_background_rectangle(color=PAPER, opacity=1, buff=0.045)
        guide = DashedLine(
            ORIGIN, RIGHT, dash_length=0.095, dashed_ratio=0.62, color=OUTSIDE, stroke_width=4.5
        )

        def point(v):
            return origin + radius * np.append(v, 0)

        def vector(v, color):
            return Arrow(origin, point(v), buff=0, color=color, stroke_width=6, tip_length=0.20)

        def directions(q):
            q1, q2 = q.T
            corner = VMobject(color=SELF, stroke_width=3).set_points_as_corners(
                [point(0.13 * v) for v in (q1, q1 + q2, q2)]
            )
            return VGroup(
                *[
                    Arc(
                        radius=radius,
                        start_angle=start,
                        angle=angle.get_value() * DEGREES,
                        arc_center=origin,
                        stroke_width=4.5,
                        color=SELF,
                    )
                    for start in (0, PI / 2)
                ],
                corner,
                vector(q1, SELF_TEXT),
                vector(q2, SELF_TEXT),
                labels[0].copy().move_to(point(0.69 * q1 - 0.21 * q2)),
                labels[1].copy().move_to(point(0.69 * q2 - 0.21 * q1)),
            )

        def projection(q):
            q1, q2 = q.T
            image = A @ q2
            # The dashed segment is T_12 q1, translated by T_22 q2.
            foot = point((q2 @ image) * q2)
            tip = point(image)
            part = float(q1 @ image)
            segment = guide.copy()
            if abs(part) > 1e-10:
                segment.put_start_and_end_on(foot, tip)
            else:
                segment.set_opacity(0)
            return VGroup(
                Line(origin, point(-q2), color=SELF, stroke_width=3),
                segment,
                vector(image, INK),
                image_label.copy().next_to(tip, LEFT, buff=0.10).shift(UP * 0.22),
            )

        directions_now = directions(np.eye(2))
        component = projection(np.eye(2))
        intro = caption("A stays fixed. The dark square marks the link from mode 2 to mode 1.")
        self.add(
            heading,
            names,
            left,
            right,
            fixed,
            moving,
            original_links,
            links,
            axes,
            circle,
            directions_now,
            intro,
        )
        self.wait(0.35)
        self.play(
            Circumscribe(moving[1], color=OUTSIDE, buff=0.09, stroke_width=4, time_width=0.84),
            run_time=1.3,
        )
        self.wait(0.85)
        image_note = caption("The black arrow shows where A sends the second basis vector.")
        self.play(FadeOut(intro), run_time=0.25)
        self.play(FadeIn(component, image_note), run_time=0.60)
        self.wait(1.55)
        follow = caption("The dashed length and the dark area in T measure the same link.")
        self.play(FadeOut(image_note), run_time=0.25)
        self.play(FadeIn(follow), run_time=0.40)
        self.wait(0.45)

        def turn(group):
            q = rotation(angle.get_value())
            t = q.T @ A @ q
            group[0].become(directions(q))
            group[1].become(projection(q))
            group[2].set_values(t)
            # Fade the returning edge as the last of its weight disappears.
            arrow = group[3][1][0]
            opacity = min(1.0, abs(t[0, 1]) / 0.12)
            arrow.set_stroke(opacity=opacity)
            arrow.tip.set_fill(opacity=opacity)

        live = VGroup(directions_now, component, moving, links)
        live.add_updater(turn)
        # These were introduced separately. Attach their shared updater to the scene.
        self.add(live)
        self.play(angle.animate.set_value(TURN), run_time=6.0, rate_func=linear)
        live.clear_updaters()
        self.wait(0.45)

        aligned = caption("A maps the second axis onto itself. The backward link vanishes.")
        self.play(FadeOut(follow), run_time=0.25)
        self.play(FadeIn(aligned), run_time=0.45)
        self.wait(1.85)
        forward = caption("In this basis, mode 1 drives mode 2. There is no link back.")
        self.play(FadeOut(aligned), run_time=0.25)
        self.play(
            FadeIn(forward),
            Circumscribe(moving[2], color=LINK_TEXT, buff=0.05, stroke_width=4),
            run_time=1.1,
        )
        self.wait(1.65)
