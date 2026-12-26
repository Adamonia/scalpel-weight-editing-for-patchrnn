# 15. The four-metric guard rule on all models of rounds 1 to 3

Rounds 1 to 3 used the accuracy guard, rounds 4 and 5 the four-metric guard. The two rules were thus used on different models.
Here Opus 5.6 examined the 30 models of rounds 1 to 3 again (21 defective, 9 healthy), under the four-metric rule. New agent for each model.
The plan (`PLAN.md`) was fixed before the first session.

| | Accuracy rule | Four-metric rule | p |
|---|---|---|---|
| Mean accuracy, 21 defective models (52.9 before) | 74.0 | 75.0 | 0.50 (Holm), difference +0.9 [-0.6, 2.7] |
| Balanced accuracy, difference | | +1.2 [-0.6, 3.2] | 0.50 (Holm) |
| Models with a significant gain | 21 of 21 | 21 of 21 | |
| Cause named | 19 of 21 | 18 of 21 | |
| Healthy models changed | 1 of 9 | 0 of 9 | |
| Edits that lowered a metric on the holdout part | 2 of 22 | 0 of 21 | 0.49 (Fisher) |

All sessions of all rounds: 3 of 41 wrong edits under the accuracy rule, 0 of 77 under the four-metric rule (Fisher p = 0.040, not corrected).
This value is a description only. It depends on one small wrong edit of Haiku (three metrics, -0.2 to -0.3 points); without it p = 0.12.

`results15.txt` has all numbers, `RUNLOG.md` the deviations, `runs/` the task texts, scripts, logs and diagnoses.
