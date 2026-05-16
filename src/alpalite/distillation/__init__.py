"""AlpaLite Phase 2 — knowledge distillation from the LoRA-adapted Alpamayo-R1
teacher into a compact, Jetson-deployable student.

Modules:

  * `student_model.AlpaLiteStudent` — DINOv2 + DETR-style trajectory regressor.
  * `dataset.StudentDataset` — student-shaped samples + optional teacher
    target lookup.
  * `distill_trainer.StudentTrainer` — single-GPU bf16 trainer with
    Hungarian-matched teacher KD + winner-take-all GT BC losses.
  * `evaluate.evaluate_student` — ADE/FDE on val with the same metric
    library used for the teacher.
"""

from alpalite.distillation.dataset import StudentDataset, student_collate
from alpalite.distillation.distill_trainer import StudentTrainer, build_trainer
from alpalite.distillation.evaluate import evaluate_student, load_student_from_checkpoint
from alpalite.distillation.student_model import (
    AlpaLiteStudent,
    StudentConfig,
    build_student,
)

__all__ = [
    "AlpaLiteStudent",
    "StudentConfig",
    "StudentDataset",
    "StudentTrainer",
    "build_student",
    "build_trainer",
    "evaluate_student",
    "load_student_from_checkpoint",
    "student_collate",
]
