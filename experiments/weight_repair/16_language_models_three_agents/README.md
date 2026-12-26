# 16. Sonnet and Haiku on the language models

In study 14 only Opus examined the 15 language models. Here Sonnet 5.6 and Haiku 5.5 examine the same models under the same rules (30 sessions).
The plan (`PLAN.md`) was fixed before the first session; the Opus results were known at this time.

| 12 defective models | Opus | Sonnet | Haiku |
|---|---|---|---|
| Mean accuracy (45.6 before) | 70.6 | 62.6 | 48.3 |
| Opus is better by (Holm p) | | 7.9 (0.002) | 22.2 (< 0.001) |
| Gain against zero (Holm p) | 25.0 (< 0.001, study 14) | 17.0 (0.25) | 2.7 (1.00) |
| Models with an edit | 12 | 4 | 1 |
| Cause named | 11 | 4 | 0 |

Sonnet repairs rounding as well as Opus in three of four models. All three agents repair Qwen2.5 (one harmful column).
With unbalanced data and later classes, Sonnet edits one of 8 models and Haiku none. Both leave the healthy models unchanged.

`results16.txt` has all numbers, `RUNLOG.md` the deviations, `runs/` the scripts, logs and diagnoses.
