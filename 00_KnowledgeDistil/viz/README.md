# Knowledge Distillation Visualizations

ManimCE scenes for `00_reto01.ipynb`.

Render the first scene from `00_KnowledgeDistil/`:

```bash
manim -ql viz/scenes/s01_temperature.py SoftmaxTemperature
manim -ql viz/scenes/s02_teacher_student_pipeline.py TeacherStudentPipeline
manim -ql viz/scenes/s03_grid_search.py GridSearchHeatmap
```

The notebook embeds the rendered videos from:

```text
media/videos/s01_temperature/480p15/SoftmaxTemperature.mp4
media/videos/s02_teacher_student_pipeline/480p15/TeacherStudentPipeline.mp4
media/videos/s03_grid_search/480p15/GridSearchHeatmap.mp4
```

Use `-qm` or `-qh` instead of `-ql` when you want a higher-quality final export.
