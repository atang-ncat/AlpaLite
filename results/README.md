# AlpaLite — Evaluation results

Curated, version-controlled snapshot of the metrics produced by each phase.
Raw training logs and per-shard intermediates live under `logs/` (gitignored);
this directory keeps only the small JSONs that summarize a finished run, so
historical numbers travel with the repo.

All metrics are ADE/FDE in meters on the `val` split (3,381 samples after
windowing), computed by `src/alpalite/eval/metrics.py`.

## Files

| File | What | Produced by |
|---|---|---|
| `teacher_zeroshot_eval.json` | Untouched Alpamayo-R1 base model (no LoRA) | `scripts/evaluate_teacher.py` (no `--checkpoint`) |
| `teacher_r64_e5_ckpt2400_eval.json` | Teacher after LoRA r=64, 5 epochs, ckpt 2400 (the deployed teacher) | `scripts/evaluate_teacher.py --checkpoint checkpoints/teacher_r64_e5/checkpoint-2400` |
| `student_v1_eval_history.jsonl` | Per-checkpoint val ADE/FDE during student training (one line per 1000-step eval) | `scripts/train_student.py` (written inline) |
| `compare_student_vs_teacher_v1_ckpt6000.json` | Side-by-side teacher vs student at the deployed checkpoint | `scripts/compare_student_vs_teacher.py` |

## Headline numbers (val, n=3,381)

| Model | minADE @ 1s | minADE @ 3s | **minADE @ full (6.4s)** | **minFDE @ full** |
|---|---|---|---|---|
| Alpamayo-R1 base (zero-shot) | see `teacher_zeroshot_eval.json` | | | |
| Teacher (LoRA r64 e5 ckpt-2400) | 0.025 m | 0.221 m | **0.939 m** | **2.217 m** |
| Student v1 ckpt-6000 (deployed) | 0.014 m | 0.058 m | **0.157 m** | **0.391 m** |
| **Δ (student vs teacher)** | −43% | −74% | **−83%** | **−82%** |

Caveats: same-distribution val. The 5–6× improvement on `min` metrics is
mostly the student being highly mode-collapsed onto the demonstrated
trajectory — great for the PID-controlled execution this model targets,
but not a generalization claim. See `deploy/jetson/README.md` for the
deployment safety checklist.
