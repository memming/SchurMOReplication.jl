"""Typography shared by the two README films."""

import subprocess
from contextlib import ExitStack

from manim import BOLD, DOWN, NORMAL, UP, Scene, Text, register_font
from palette import INK, PAPER


def label(text, size=27, color=INK, weight=NORMAL):
    return Text(text, font="Lato", font_size=size, color=color, weight=weight)


def title(text):
    return Text(text, font="Libertinus Serif", font_size=41, weight=BOLD, color=INK).to_edge(
        UP, buff=0.43
    )


def caption(text):
    return label(text, 30).to_edge(DOWN, buff=0.46)


class FigureScene(Scene):
    def setup(self):
        self.camera.background_color = PAPER
        self.fonts = ExitStack()
        for filename in ("LibertinusSerif-Bold.otf", "Lato-Regular.ttf", "Lato-Bold.ttf"):
            path = subprocess.check_output(["kpsewhich", filename], text=True).strip()
            self.fonts.enter_context(register_font(path))

    def tear_down(self):
        self.fonts.close()
