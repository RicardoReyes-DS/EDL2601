"""Animate how temperature reveals soft targets in Knowledge Distillation."""

from __future__ import annotations

import numpy as np
from manim import (
    BLUE,
    DOWN,
    GREEN,
    ORANGE,
    UR,
    UP,
    WHITE,
    YELLOW,
    FadeIn,
    FadeOut,
    Rectangle,
    Scene,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)


class SoftmaxTemperature(Scene):
    """Show how dividing logits by T softens the teacher distribution."""

    def construct(self) -> None:
        logits = np.array([3.0, 1.0, -1.0])
        labels = ("clase 0", "clase 1", "clase 2")
        colors = (BLUE, ORANGE, GREEN)
        temperature = ValueTracker(1.0)

        title = Text("Temperatura: de hard target a soft targets", font_size=34)
        title.to_edge(UP)

        formula = Text(
            "p_i(T) = exp(z_i / T) / sum_j exp(z_j / T)",
            font_size=32,
        )
        formula.next_to(title, DOWN, buff=0.35)

        bars = always_redraw(
            lambda: self._probability_bars(
                self._softmax(logits, temperature.get_value()),
                labels,
                colors,
            )
        )

        t_label = always_redraw(
            lambda: VGroup(
                Text("T = ", font_size=36),
                Text(f"{temperature.get_value():.2f}", font_size=36),
            )
            .arrange()
            .to_corner(UR)
        )

        explanation = Text(
            "Al subir T, las clases secundarias ganan masa: ahi vive el dark knowledge.",
            font_size=26,
            color=YELLOW,
        )
        explanation.to_edge(DOWN)

        self.play(Write(title), Write(formula))
        self.play(FadeIn(bars), FadeIn(t_label), FadeIn(explanation))
        self.play(temperature.animate.set_value(4.0), run_time=4)
        self.play(temperature.animate.set_value(10.0), run_time=3)
        self.wait(1)
        self.play(FadeOut(explanation))

        closing = Text(
            "El estudiante aprende la distribucion completa, no solo la clase ganadora.",
            font_size=28,
            color=WHITE,
        ).to_edge(DOWN)
        self.play(FadeIn(closing))
        self.wait(2)

    @staticmethod
    def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
        scaled = logits / temperature
        exp = np.exp(scaled - scaled.max())
        return exp / exp.sum()

    @staticmethod
    def _probability_bars(
        probabilities: np.ndarray,
        labels: tuple[str, ...],
        colors: tuple[str, ...],
    ) -> VGroup:
        baseline = -2.0
        max_height = 3.2
        bar_width = 0.85
        spacing = 1.7
        group = VGroup()

        for index, (probability, label, color) in enumerate(
            zip(probabilities, labels, colors, strict=True)
        ):
            x_position = (index - 1) * spacing
            height = max(float(probability) * max_height, 0.02)
            bar = Rectangle(
                width=bar_width,
                height=height,
                fill_color=color,
                fill_opacity=0.85,
                stroke_color=WHITE,
                stroke_width=1.5,
            )
            bar.move_to([x_position, baseline + height / 2, 0])

            value = Text(f"{probability:.2f}", font_size=24)
            value.next_to(bar, UP, buff=0.15)

            name = Text(label, font_size=24)
            name.next_to(bar, DOWN, buff=0.2)

            group.add(bar, value, name)

        return group
