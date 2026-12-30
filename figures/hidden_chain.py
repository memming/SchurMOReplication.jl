"""One continuous scene. From the repository root, run make -C figures movie."""

import numpy as np
from film import FigureScene, caption, label, title
from hinton import Weights, cell, grid, tile
from manim import *
from palette import INK, LINK, LINK_TEXT, MUTED, OUTSIDE, SELF
from visuals import load_chain, percentage, reverse_mode_signs, roles


def penalty(pitch, cross=False):
    offset = 0.18 * pitch
    slash = Line(offset * DL, offset * UR, color=OUTSIDE, stroke_width=3.2)
    if cross:
        return VGroup(slash, slash.copy().rotate(PI / 2))
    return slash


def key(shape, text):
    return VGroup(shape, label(text)).arrange(RIGHT, buff=0.17)


def connection(kind):
    return VGroup(
        label(f"{kind} 1", 25, weight=BOLD),
        Arrow(
            LEFT * 0.42, RIGHT * 0.42, color=LINK_TEXT, tip_length=0.18, stroke_width=4.5, buff=0
        ),
        label(f"{kind} 2", 25, weight=BOLD),
    ).arrange(RIGHT, buff=0.16)


def pattern(values, center, width, gain):
    """Signed weights of one mode. Bar positions follow the input variables."""
    half = RIGHT * width / 2
    axis = Line(center - half, center + half, stroke_width=2, color=MUTED)
    bars = VGroup()
    for i, coefficient in enumerate(values):
        base = axis.point_from_proportion((i + 0.5) / len(values))
        bar = Rectangle(
            width=0.75 * width / len(values),
            height=abs(coefficient) * gain,
            fill_color=INK,
            fill_opacity=1,
            stroke_width=0,
        )
        bars.add(bar.move_to(base + UP * coefficient * gain / 2))
    return VDict({"axis": axis, "bars": bars})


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

        # A stays put as the viewer learns to read one lower-diagonal link.
        question = title("Where is the chain in this dense matrix?")
        input_name = label("Synthetic input A", 29, weight=BOLD).next_to(left, UP, buff=0.27)
        target_name = label("Chain pattern", 29, weight=BOLD).next_to(right, UP, buff=0.27)
        input_marks = Weights(left, A, limit)
        legend = VGroup(
            key(tile(SELF, 0.26), "Self"),
            key(tile(LINK, 0.26), "One step forward"),
            key(tile(OUTSIDE, 0.26), "Off chain"),
        )
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.4).match_y(left)
        intro = caption("Square area shows weight magnitude in the input.")
        diagonal = VGroup(
            *[tile(SELF, pitch * 0.91).move_to(cell(right, pitch, i, i)) for i in range(n)]
        )
        links = VGroup(
            *[tile(LINK, pitch * 0.91).move_to(cell(right, pitch, j + 1, j)) for j in range(n - 1)]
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
                above.add(penalty(pitch).move_to(cell(right, pitch, i, j)))
            elif i > j + 1:
                jumps.add(penalty(pitch, cross=True).move_to(cell(right, pitch, i, j)))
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
        current = Weights(right, history[0], limit)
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
        anchor = value.get_center()
        previous = -1

        def update_fit(group):
            nonlocal previous
            k = round(index.get_value())
            if k == previous:
                return
            previous = k
            group[0].set_values(history[k])
            iteration.set_value(k)
            value.become(label(percentage(data["outside"][k]), 39, OUTSIDE, BOLD).move_to(anchor))

        live.add_updater(update_fit)
        # Spend time on the first changes, then accelerate through convergence.
        self.play(index.animate.set_value(len(history) - 1), rate_func=lambda t: t**3, run_time=8)
        live.clear_updaters()
        self.wait(1.6)

        # Compare the same cell in two different coordinate systems.
        q, t = data["basis"][-1], history[-1]
        meaning = title("Does one mode link identify a synapse?")
        direct = Square(side_length=pitch, color=LINK_TEXT, stroke_width=5)
        direct.move_to(cell(left, pitch, 1, 0))
        selected = direct.copy().move_to(cell(right, pitch, 1, 0))
        neuron_link = VGroup(MathTex(r"A_{21}", color=INK), connection("Neuron"))
        mode_link = VGroup(MathTex(r"T_{21}", color=INK), connection("Mode"))
        VGroup(neuron_link.arrange(DOWN), mode_link.arrange(DOWN)).arrange(DOWN, buff=0.75)
        original = caption(f"Imagine {n} neurons. In A, this weight goes from neuron 1 to 2.")
        compare = caption("The same cell in T links two modes. What is a mode?")
        self.play(FadeOut(rotate, energy, equations, step, readout), run_time=0.45)
        self.play(FadeIn(meaning, original, neuron_link), Create(direct), run_time=0.65)
        self.wait(2.40)
        self.play(FadeOut(original), run_time=0.25)
        self.play(FadeIn(compare, mode_link), Create(selected), run_time=0.65)
        self.wait(2.25)

        # Read the first link as a relation between two signed patterns.
        neurons = caption(f"Each column of Q mixes the {n} neurons into one mode.")
        pair = VGroup()
        for j in range(2):
            baseline = 0.90 - j * 2.26
            bars = pattern(q[:, j], baseline * UP, width=3.45, gain=1.48)
            tag = (
                VGroup(
                    label(f"Mode {j + 1}", 27, weight=BOLD),
                    MathTex(rf"(q_{j + 1})", font_size=32, color=INK),
                )
                .arrange(RIGHT, buff=0.1)
                .set_y(baseline + 1.04)
            )
            pair.add(VDict({"label": tag, "pattern": bars}))
        self.play(FadeOut(compare, neuron_link, mode_link, direct), run_time=0.35)
        self.play(FadeIn(neurons, pair[0]), run_time=0.5)
        self.play(FadeIn(pair[1]), run_time=0.5)
        self.wait(1.90)
        reading = caption("Each bar is one neuron's weight. Downward bars are negative.")
        self.play(FadeOut(neurons), run_time=0.25)
        self.play(FadeIn(reading), run_time=0.40)
        self.wait(2.20)

        # The same neuron can contribute with opposite signs in the two modes.
        shared = 4  # Neuron 5 also supplies the one-neuron input at the end.
        common = caption(f"Neuron {shared + 1} contributes to both modes, with opposite signs.")
        marks = VGroup(
            *[
                SurroundingRectangle(
                    row["pattern"]["bars"][shared], buff=0.055, color=LINK_TEXT, stroke_width=3.5
                )
                for row in pair
            ]
        )
        self.play(FadeOut(reading), run_time=0.25)
        self.play(FadeIn(common), Create(marks), run_time=0.60)
        self.wait(2.0)

        # Follow a single nonzero term in the matrix product, then sum all of them.
        terms = np.outer(q[:, 1], q[:, 0]) * A
        j, i = np.argmax(abs(q[:, :2]), axis=0)
        source = pair[0]["pattern"]["bars"][j]
        target = pair[1]["pattern"]["bars"][i]
        term = direct.copy().move_to(cell(left, pitch, i, j))
        factors = VGroup(
            *[
                SurroundingRectangle(bar, buff=0.055, color=LINK_TEXT, stroke_width=3.5)
                for bar in (source, target)
            ]
        )
        breakdown = title("How much does one neuron pair contribute?")
        weight = caption(f"Start with the weight from neuron {j + 1} to neuron {i + 1} in A.")
        multiply = caption("Multiply it by the two marked weights to get one term.")
        product = MathTex(
            rf"({q[i, 1]:.3f}) \times {A[i, j]:.3f} \times ({q[j, 0]:.3f})"
            rf"\approx {terms[i, j]:+.3f}",
            font_size=35,
            color=INK,
        ).set_y(-2.61)
        self.play(FadeOut(meaning, common, marks), run_time=0.30)
        self.play(FadeIn(breakdown, weight), Create(term), run_time=0.60)
        self.wait(2.10)
        self.play(FadeOut(weight), run_time=0.25)
        self.play(FadeIn(multiply), Create(factors), run_time=0.60)
        self.play(FadeIn(product), run_time=0.40)
        self.wait(2.30)

        # A plus or minus is a sign marker, with one marker per input cell.
        # Place them on the same row and column pitch as the two Hinton diagrams.
        signs = VGroup()
        minus = Line(LEFT * 0.085, RIGHT * 0.085, stroke_width=2.3, color=INK)
        plus = VGroup(minus.copy(), minus.copy().rotate(PI / 2))
        for row, values in enumerate(terms):
            line = VGroup()
            for col, value in enumerate(values):
                mark = plus if value > 0 else minus
                line.add(mark.copy().move_to(cell(left, pitch, row, col)))
            signs.add(line)
        signs.set_x(0)
        total = title("One mode link combines many neuron pairs")
        repeat = caption(
            f"Repeat for all {terms.size} entries. Some terms add and others subtract."
        )
        term_label = label("Sign of each term", 29, weight=BOLD).match_y(input_name)
        self.play(FadeOut(breakdown, multiply, term, factors, pair, product), run_time=0.40)
        self.play(FadeIn(total, repeat, term_label), run_time=0.50)
        self.play(LaggedStart(*map(FadeIn, signs), lag_ratio=0.23), run_time=1.75)
        self.wait(1.4)

        addition = caption("Add the terms. Their sum gives the link from mode 1 to mode 2.")
        expression = MathTex(r"T_{21} = q_2^\top A q_1", color=INK, font_size=42)
        expression.move_to(0.52 * UP)
        intermode = connection("Mode").set_y(-0.49)
        self.play(FadeOut(repeat), run_time=0.25)
        self.play(
            FadeIn(addition),
            FadeOut(term_label),
            FadeOut(signs, scale=0.065, target_position=selected),
            run_time=1.0,
        )
        self.play(
            FadeIn(expression, intermode),
            Circumscribe(selected, buff=0.06, color=LINK_TEXT, stroke_width=3),
            run_time=0.95,
        )
        self.wait(1.35)
        takeaway = caption("One sum cannot tell us which two neurons share a synapse.")
        self.play(FadeOut(addition), run_time=0.25)
        self.play(FadeIn(takeaway), run_time=0.40)
        self.wait(2.10)

        # Read the first three columns as signed patterns in the input space.
        # Each row uses its own consistent signs for the basis and the couplings.
        ambiguity = title("Can the same input give opposite link signs?")
        positions = (-0.86, 2.36, 5.58)
        headings = VGroup(
            *[
                label(f"Mode {j + 1}", 27, weight=BOLD).match_y(input_name).set_x(x)
                for j, x in enumerate(positions)
            ]
        )

        def chain_row(basis, weights, y):
            patterns = VGroup(
                *[
                    pattern(basis[:, j], np.array([x, y, 0]), width=2.02, gain=1.52)
                    for j, x in enumerate(positions)
                ]
            )
            arrows = VGroup()
            for j in range(len(patterns) - 1):
                arrow = Arrow(
                    patterns[j]["axis"].get_right(),
                    patterns[j + 1]["axis"].get_left(),
                    color=LINK_TEXT,
                    stroke_width=4.5,
                    tip_length=0.19,
                    buff=0.09,
                )
                sign = MathTex("+" if weights[j + 1, j] > 0 else "-", color=INK, font_size=52)
                arrows.add(VGroup(arrow, sign.next_to(arrow, UP, buff=0.10)))
            return patterns, arrows

        top, top_links = chain_row(q, t, 1.04)
        other_q, other_t = reverse_mode_signs(q, t)
        bottom, bottom_links = chain_row(other_q, other_t, -1.20)
        initial = caption("In the fitted basis, the first two links are positive.")
        self.play(
            FadeOut(total, takeaway, expression, intermode, selected, mode_name, right, current),
            run_time=0.50,
        )
        self.play(FadeIn(ambiguity, headings, initial), run_time=0.50)
        self.play(FadeIn(top), run_time=0.55)
        self.play(FadeIn(top_links), run_time=0.55)
        self.wait(1.65)
        direction = caption("Each mode is an axis. We choose which end is positive.")
        self.play(FadeOut(initial), run_time=0.25)
        self.play(FadeIn(direction), run_time=0.50)
        self.wait(2.35)
        reverse = caption("Reverse every bar in modes 1 and 3. Keep mode 2 unchanged.")
        self.play(FadeOut(direction), run_time=0.25)
        self.play(FadeIn(reverse), TransformFromCopy(top, bottom), run_time=1.20)
        self.wait(1.55)
        changed = caption("Both links shown change sign. Their magnitudes stay the same.")
        self.play(FadeOut(reverse), run_time=0.25)
        self.play(FadeIn(changed, bottom_links), run_time=0.65)
        self.wait(2.30)

        # Isolate one route from a single active neuron. The first mode's
        # coefficient and the link out of that mode both reverse sign.
        through = title("What reaches mode 2 through the first link?")
        stimulus = caption(f"Activate neuron {shared + 1} alone. Follow its bar in mode 1.")
        bar_sign = label("Bar times link", 26, weight=BOLD).move_to(headings[2])
        highlights = VGroup(
            *[
                SurroundingRectangle(
                    row[0]["bars"][shared], buff=0.045, color=LINK_TEXT, stroke_width=3.5
                )
                for row in (top, bottom)
            ]
        )
        products = VGroup()
        for basis, weights, row in ((q, t, top), (other_q, other_t, bottom)):
            bar, link = basis[shared, 0], weights[1, 0]
            signs = ["+" if v > 0 else "-" for v in (bar, link, bar * link)]
            product = MathTex(
                rf"{signs[0]} \times {signs[1]} = {signs[2]}", font_size=43, color=INK
            )
            product.match_x(headings[2]).match_y(row[0]["axis"])
            products.add(product)
        self.play(
            FadeOut(
                ambiguity, changed, headings[2], top[2], bottom[2], top_links[1], bottom_links[1]
            ),
            run_time=0.40,
        )
        self.play(FadeIn(through, stimulus, bar_sign), Create(highlights), run_time=0.60)
        self.wait(1.9)
        positive = caption("Above, the bar and the link are both positive.")
        self.play(FadeOut(stimulus), run_time=0.25)
        self.play(FadeIn(positive, products[0]), run_time=0.50)
        self.wait(1.65)
        cancel = caption("Below, the two minus signs cancel. The same signal reaches mode 2.")
        self.play(FadeOut(positive), run_time=0.25)
        self.play(FadeIn(cancel, products[1]), run_time=0.50)
        self.wait(2.40)
        same = caption(f"With all {n} modes, either sign choice reconstructs the same A.")
        identity = MathTex(r"A = Q T Q^\top", color=INK, font_size=36).next_to(
            left, DOWN, buff=0.26
        )
        self.play(FadeOut(cancel), run_time=0.25)
        self.play(FadeIn(same, identity), run_time=0.55)
        self.wait(1.95)
        lesson = caption("A positive mode link alone cannot identify an excitatory synapse.")
        self.play(FadeOut(same), run_time=0.25)
        self.play(FadeIn(lesson), run_time=0.45)
        self.wait(2.50)
