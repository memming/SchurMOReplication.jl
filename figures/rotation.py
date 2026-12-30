"""One continuous two-axis demonstration. Run make -C figures rotation."""

import numpy as np
from film import FigureScene, caption, label, title
from manim import *
from palette import GRID, INK, LINK_TEXT, MUTED, PAPER, SELF, SELF_TEXT
from visuals import TURN, load_chain, rotation


def set_entries(matrix, values):
    for entry, value in zip(matrix.get_entries(), values.flat, strict=True):
        rounded = round(float(value), 2)
        if entry.get_value() != rounded:
            entry.set_value(rounded or 0.0)


def matrix_row(label, values, height, color=INK):
    # Reserve room for signs before fixing the bracket positions.
    matrix = DecimalMatrix(
        np.full((2, 2), -1.0),
        element_to_mobject_config={
            "num_decimal_places": 2,
            "font_size": 37,
            "edge_to_fix": RIGHT,
            "color": color,
        },
        h_buff=1.56,
        v_buff=0.59,
        bracket_v_buff=0.16,
        bracket_h_buff=0.19,
        element_alignment_corner=RIGHT,
    )
    matrix.get_brackets().set_color(color)
    matrix.move_to([4.50, height, 0])
    set_entries(matrix, values)
    lhs = MathTex(label, color=color, font_size=41).next_to(matrix, LEFT, buff=0.24)
    return VGroup(lhs, matrix)


class RotateBasis(FigureScene):
    def construct(self):
        # A standalone two-mode example using the same coefficients as the README.
        pair = load_chain()["reference"][:2, :2]
        basis = rotation(TURN)
        A = basis @ pair @ basis.T
        angle = ValueTracker(0)
        origin = np.array([-3.77, -0.07, 0])
        radius = 2.03

        def point(v):
            return origin + radius * np.append(v, 0)

        def vector(v, color):
            return Arrow(origin, point(v), buff=0, color=color, stroke_width=5, tip_length=0.18)

        circle = Circle(radius=radius, color=GRID, stroke_width=3).move_to(origin)
        axes = VGroup(
            *[
                Line(origin - radius * u, origin + radius * u, stroke_width=2, color=GRID)
                for u in (RIGHT, UP)
            ]
        )
        labels = [MathTex(rf"q_{i}", color=SELF_TEXT, font_size=40) for i in (1, 2)]

        def moving_axes():
            q1, q2 = rotation(angle.get_value()).T
            corner = VMobject(color=SELF, stroke_width=2.5).set_points_as_corners(
                [point(0.10 * v) for v in (q1, q1 + q2, q2)]
            )
            turn = Arc(
                radius=0.63,
                angle=angle.get_value() * DEGREES,
                arc_center=origin,
                color=SELF,
                stroke_width=3,
            )
            return VGroup(
                turn,
                corner,
                vector(q1, SELF_TEXT),
                vector(q2, SELF_TEXT),
                labels[0].copy().move_to(point(1.19 * q1)),
                labels[1].copy().move_to(point(1.19 * q2)),
            )

        heading = title("What does a rotation matrix do?")
        note = caption("The columns of Q are perpendicular unit vectors.")
        unit = MathTex(r"Q^\top Q = I", font_size=42, color=MUTED).move_to([3.28, -1.91, 0])
        trig = MathTex(
            r"Q(\theta)=\begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix}",
            font_size=40,
            color=INK,
        ).move_to([3.28, 0, 0])
        Q_row = matrix_row(r"Q = [q_1\ q_2] \approx", np.eye(2), 1.90, SELF_TEXT)
        theta = DecimalNumber(
            0, num_decimal_places=1, unit=r"^\circ", edge_to_fix=RIGHT, font_size=36, color=INK
        )
        theta.move_to([-1.06, 2.52, 0])
        prefix = MathTex(r"\theta=", color=INK, font_size=36).next_to(theta, LEFT, buff=0.12)
        directions = always_redraw(moving_axes)

        def update_q(group):
            degrees = angle.get_value()
            group[0].set_value(round(degrees, 1) or 0.0)
            group[2].next_to(group[0], LEFT, buff=0.12)
            set_entries(group[1][1], rotation(degrees))

        controls = VGroup(theta, Q_row, prefix)
        controls.add_updater(update_q)
        self.add(heading, axes, circle, controls, directions, trig, unit, note)
        self.wait(1.6)
        self.play(angle.animate.set_value(90), run_time=3.0)
        self.wait(0.65)
        self.play(angle.animate.set_value(0), run_time=2.3)

        question = title("Can a turn remove a coupling?")
        fixed = matrix_row(r"A =", A, 0)
        T_row = matrix_row(r"T = Q^\top A Q \approx", A, -1.90)
        for entry, color in zip(
            T_row[1].get_entries(), (SELF_TEXT, INK, LINK_TEXT, SELF_TEXT), strict=True
        ):
            entry.set_color(color)
        map_note = caption("Keep A fixed. Read its action in the rotating basis.")
        self.play(FadeOut(heading, unit, trig, note), run_time=0.38)
        self.play(FadeIn(question, fixed, T_row, map_note), run_time=0.65)
        self.wait(1.85)

        image_label = MathTex(r"Aq_2", color=INK, font_size=36)
        image_label.add_background_rectangle(color=PAPER, opacity=1, buff=0.04)

        def action():
            q1, q2 = rotation(angle.get_value()).T
            image = A @ q2
            # The dashed segment is the component T_12 q1, translated by T_22 q2.
            foot = point((q2 @ image) * q2)
            tip = point(image)
            part = float(q1 @ image)
            marks = VGroup(
                Line(origin, foot, color=SELF, stroke_width=3),
                vector(image, INK),
                image_label.copy().next_to(tip, LEFT, buff=0.13),
            )
            if abs(part) > 1e-6:
                marks.add(
                    DashedLine(
                        foot, tip, dash_length=0.09, dashed_ratio=0.62, color=INK, stroke_width=3.5
                    )
                )
            return marks

        geometry = action()
        backward = T_row[1].get_entries()[1]
        box = SurroundingRectangle(backward, color=INK, corner_radius=0, buff=0.13, stroke_width=2)
        component = (
            VGroup(
                label("The dashed segment shows", 30),
                MathTex(r"T_{12},", color=INK, font_size=36),
                label("the component of", 30),
                MathTex(r"Aq_2", color=INK, font_size=36),
                label("along", 30),
                MathTex(r"q_1.", color=INK, font_size=36),
            )
            .arrange(RIGHT, buff=0.12)
            .match_y(note)
        )
        self.play(FadeOut(map_note), run_time=0.25)
        self.play(FadeIn(geometry, component), Create(box), run_time=0.65)
        self.wait(1.5)

        def update_map(group):
            q = rotation(angle.get_value())
            set_entries(group[0][1], q.T @ A @ q)
            group[1].become(action())

        effect = VGroup(T_row, geometry)
        effect.add_updater(update_map)
        # These were introduced separately. Attach their shared updater to the scene.
        self.add(effect)
        self.play(angle.animate.set_value(TURN), run_time=6.0, rate_func=linear)
        effect.clear_updaters()
        controls.clear_updaters()
        directions.clear_updaters()
        self.wait(0.5)

        result = basis.T @ A @ basis
        aligned = MathTex(
            rf"Aq_2 = {result[1, 1]:.1f}\,q_2,\qquad T_{{12}}=0", color=INK, font_size=38
        ).move_to([-3.77, -2.54, 0])
        zero = caption("A maps the second axis onto itself. The backward link vanishes.")
        self.play(FadeOut(component), run_time=0.25)
        self.play(FadeIn(aligned, zero), run_time=0.48)
        self.wait(2.45)
        forward = T_row[1].get_entries()[2]
        link = SurroundingRectangle(
            forward, color=LINK_TEXT, corner_radius=0, buff=0.13, stroke_width=3
        )
        final = caption(
            f"The forward link remains. Mode 1 drives mode 2 with weight {result[1, 0]:.0f}."
        )
        self.play(FadeOut(zero, box), run_time=0.30)
        self.play(FadeIn(final), Create(link), run_time=0.55)
        self.wait(2.2)
