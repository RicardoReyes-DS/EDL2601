"""Animate the alpha/T grid search results as a heatmap."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from manim import (
    BLACK,
    BLUE,
    DOWN,
    GREEN,
    LEFT,
    ORANGE,
    RED,
    RIGHT,
    UP,
    WHITE,
    YELLOW,
    Create,
    FadeIn,
    FadeOut,
    Indicate,
    Rectangle,
    Scene,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
    interpolate_color,
)


@dataclass(frozen=True)
class GridResult:
    """One validation result from the KD grid search."""

    alpha: float
    temperature: float
    acc_student: float
    f1_student: float
    acc_teacher: float
    f1_teacher: float


class GridSearchHeatmap(Scene):
    """Reveal grid-search F1 results one cell at a time and highlight the winner."""

    def construct(self) -> None:
        results = self._load_results()
        best = max(results, key=lambda item: item.f1_student)
        min_f1 = min(item.f1_student for item in results)
        max_f1 = max(item.f1_student for item in results)

        title = Text("Grid search: alpha vs temperatura", font_size=36)
        subtitle = Text("Cada celda muestra F1 de validacion del estudiante", font_size=24)
        title.to_edge(UP)
        subtitle.next_to(title, DOWN, buff=0.2)

        alphas = sorted({item.alpha for item in results})
        temps = sorted({item.temperature for item in results})
        cell_width = 1.55
        cell_height = 0.88
        x_positions = {temp: (index - 1) * 1.95 for index, temp in enumerate(temps)}
        y_positions = {alpha: 0.6 - index * 1.15 for index, alpha in enumerate(alphas)}

        grid = VGroup()
        cell_groups: dict[tuple[float, float], VGroup] = {}

        x_axis_label = Text("Temperatura T", font_size=24, color=WHITE)
        x_axis_label.move_to([0, 1.78, 0])
        y_axis_label = Text("alpha", font_size=24, color=WHITE)
        y_axis_label.move_to([-4.15, -0.55, 0])

        header_labels = VGroup(x_axis_label, y_axis_label)
        for temp in temps:
            label = Text(f"T={temp:.0f}", font_size=22, color=WHITE)
            label.move_to([x_positions[temp], 1.35, 0])
            header_labels.add(label)

        for alpha in alphas:
            label = Text(f"alpha={alpha:.1f}", font_size=22, color=WHITE)
            label.move_to([-3.15, y_positions[alpha], 0])
            header_labels.add(label)

        for item in results:
            key = (item.alpha, item.temperature)
            x = x_positions[item.temperature]
            y = y_positions[item.alpha]
            outline = Rectangle(
                width=cell_width,
                height=cell_height,
                stroke_color=WHITE,
                stroke_width=2,
                fill_opacity=0,
            )
            outline.move_to([x, y, 0])
            grid.add(outline)

            fill = Rectangle(
                width=cell_width,
                height=cell_height,
                stroke_color=WHITE,
                stroke_width=2,
                fill_color=self._score_color(item.f1_student, min_f1, max_f1),
                fill_opacity=0.82,
            )
            fill.move_to(outline.get_center())
            value = Text(f"{item.f1_student:.3f}", font_size=24, color=BLACK)
            value.move_to(outline.get_center())
            cell_groups[key] = VGroup(fill, value)

        teacher_baseline = Text(
            f"Profesor baseline F1 = {results[0].f1_teacher:.3f}",
            font_size=24,
            color=BLUE,
        )
        teacher_baseline.to_edge(DOWN).shift(0.75 * UP)

        insight = Text(
            "La mejor zona aparece con alpha bajo y T alto: el estudiante usa ground truth sin perder dark knowledge.",
            font_size=24,
            color=YELLOW,
        )
        insight.to_edge(DOWN)

        self.play(Write(title), FadeIn(subtitle))
        self.play(FadeIn(header_labels), Create(grid))

        for item in results:
            key = (item.alpha, item.temperature)
            self.play(FadeIn(cell_groups[key]), run_time=0.38)

        best_group = cell_groups[(best.alpha, best.temperature)]
        highlight = SurroundingRectangle(
            best_group,
            color=YELLOW,
            buff=0.08,
            stroke_width=5,
        )
        best_label = Text(
            f"Mejor: alpha={best.alpha:.1f}, T={best.temperature:.0f}, F1={best.f1_student:.3f}",
            font_size=28,
            color=YELLOW,
        )
        best_label.next_to(grid, RIGHT, buff=0.65)

        self.play(Create(highlight), FadeIn(best_label), FadeIn(teacher_baseline))
        self.play(Indicate(best_group, color=YELLOW), run_time=1.5)
        self.wait(0.5)
        self.play(FadeOut(teacher_baseline), FadeIn(insight))
        self.wait(2)

    @staticmethod
    def _load_results() -> list[GridResult]:
        path = Path(__file__).resolve().parents[1] / "assets" / "grid_search_results.csv"
        with path.open(newline="") as csv_file:
            rows = csv.DictReader(csv_file)
            return [
                GridResult(
                    alpha=float(row["alpha"]),
                    temperature=float(row["T"]),
                    acc_student=float(row["acc_student"]),
                    f1_student=float(row["f1_student"]),
                    acc_teacher=float(row["acc_teacher"]),
                    f1_teacher=float(row["f1_teacher"]),
                )
                for row in rows
            ]

    @staticmethod
    def _score_color(score: float, min_score: float, max_score: float):
        if max_score == min_score:
            return GREEN
        normalized = (score - min_score) / (max_score - min_score)
        if normalized < 0.5:
            return interpolate_color(RED, ORANGE, normalized * 2)
        return interpolate_color(ORANGE, GREEN, (normalized - 0.5) * 2)
