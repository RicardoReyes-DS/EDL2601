"""Animate the teacher-student flow used in Knowledge Distillation."""

from __future__ import annotations

from manim import (
    BLACK,
    BLUE,
    DOWN,
    GREEN,
    LEFT,
    ORANGE,
    PURPLE,
    RED,
    RIGHT,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    Indicate,
    MovingCameraScene,
    RoundedRectangle,
    Text,
    VGroup,
    Write,
)


class TeacherStudentPipeline(MovingCameraScene):
    """Show how text, teacher logits, soft targets, and student loss connect."""

    def construct(self) -> None:
        title = Text("Pipeline de Knowledge Distillation", font_size=36)
        title.to_edge(UP)

        teacher_color = BLUE
        student_color = GREEN

        input_box = self._box("texto\nfinanciero", ORANGE)
        tokenizer_box = self._box("Tokenizer\nWordPiece", PURPLE)
        teacher_box = self._box("Profesor\nFinBERT 3 clases\ncongelado", teacher_color)
        softmax_box = self._box("softmax(T)\nsoft targets", YELLOW)
        bridge_box = self._box("puente 3 -> 2\nrenormaliza", RED)
        student_box = self._box("Estudiante\nFinBERT 2 clases\nentrenable", student_color)
        loss_box = self._box("loss hibrida\nalpha*KD + (1-alpha)*CE", WHITE, width=3.3)

        input_box.move_to([-4.75, 1.55, 0])
        tokenizer_box.move_to([0, 1.55, 0])
        teacher_box.move_to([4.75, 1.55, 0])
        softmax_box.move_to([4.75, -0.85, 0])
        bridge_box.move_to([0, -0.85, 0])
        student_box.move_to([-4.75, -0.85, 0])
        loss_box.move_to([-4.75, -2.85, 0])

        token_arrow = self._labeled_arrow(
            input_box.get_right(),
            tokenizer_box.get_left(),
            "tokens",
            0.25 * UP,
        )
        ids_arrow = self._labeled_arrow(
            tokenizer_box.get_right(),
            teacher_box.get_left(),
            "ids + mask",
            0.25 * UP,
        )
        logits_arrow = self._labeled_arrow(
            teacher_box.get_bottom(),
            softmax_box.get_top(),
            "logits 3D",
            0.42 * RIGHT,
        )
        soft_targets_arrow = self._labeled_arrow(
            softmax_box.get_left(),
            bridge_box.get_right(),
            "q(T)",
            0.25 * UP,
        )
        bridge_to_student = self._labeled_arrow(
            bridge_box.get_left(),
            student_box.get_right(),
            "target suave",
            0.25 * UP,
        )
        student_to_loss = self._labeled_arrow(
            student_box.get_bottom(),
            loss_box.get_top(),
            "p_s(T)",
            0.42 * LEFT,
        )

        hard_label = Text("label real", font_size=22, color=WHITE)
        hard_label.next_to(loss_box, RIGHT, buff=0.65)
        hard_arrow = Arrow(
            hard_label.get_left(),
            loss_box.get_right(),
            buff=0.2,
            stroke_width=3,
            color=WHITE,
            max_tip_length_to_length_ratio=0.12,
        )

        explanation = Text(
            "El profesor no cambia: solo produce una distribucion rica que guia al estudiante.",
            font_size=25,
            color=YELLOW,
        ).to_edge(DOWN)

        self.play(Write(title))
        self.play(GrowFromCenter(input_box), run_time=0.5)
        self.play(Create(token_arrow), GrowFromCenter(tokenizer_box), run_time=0.8)
        self.play(Create(ids_arrow), GrowFromCenter(teacher_box), run_time=0.8)
        self.play(Indicate(teacher_box, color=teacher_color), run_time=0.8)
        self.play(Create(logits_arrow), GrowFromCenter(softmax_box), run_time=0.8)
        self.play(Create(soft_targets_arrow), GrowFromCenter(bridge_box), run_time=0.8)
        self.play(Create(bridge_to_student), GrowFromCenter(student_box), run_time=0.8)
        self.play(Create(student_to_loss), GrowFromCenter(loss_box), run_time=0.8)
        self.play(FadeIn(hard_label), Create(hard_arrow), FadeIn(explanation))

        self.play(
            Indicate(softmax_box, color=YELLOW),
            Indicate(bridge_box, color=RED),
            Indicate(student_box, color=student_color),
            run_time=2,
        )
        self.wait(1)

        closing = Text(
            "KD = imitar al profesor + respetar el ground truth",
            font_size=30,
            color=WHITE,
        ).to_edge(DOWN)
        self.play(FadeOut(explanation), FadeIn(closing))
        self.wait(2)

    @staticmethod
    def _box(
        label: str,
        color: str,
        width: float = 2.55,
        height: float = 1.35,
    ) -> VGroup:
        rectangle = RoundedRectangle(
            corner_radius=0.18,
            width=width,
            height=height,
            stroke_color=color,
            stroke_width=3,
            fill_color=color,
            fill_opacity=0.16,
        )
        text = Text(label, font_size=23, line_spacing=0.8)
        text.move_to(rectangle.get_center())
        return VGroup(rectangle, text)

    @staticmethod
    def _labeled_arrow(
        start_point,
        end_point,
        label: str,
        label_shift,
    ) -> VGroup:
        arrow = Arrow(
            start_point,
            end_point,
            buff=0.26,
            stroke_width=3,
            color=WHITE,
            max_tip_length_to_length_ratio=0.12,
        )
        text = Text(label, font_size=18, color=WHITE)
        text.move_to(arrow.get_center() + label_shift)
        background = RoundedRectangle(
            corner_radius=0.08,
            width=text.width + 0.25,
            height=text.height + 0.14,
            stroke_width=0,
            fill_color=BLACK,
            fill_opacity=0.78,
        )
        background.move_to(text.get_center())
        label_group = VGroup(background, text)
        label_group.set_z_index(2)
        return VGroup(arrow, label_group)
