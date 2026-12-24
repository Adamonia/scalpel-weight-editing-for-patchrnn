# 10. Which metric should the guard use?
All earlier guard rules used accuracy. This study compares accuracy, balanced accuracy, macro F1 and MCC (plan: `PLAN.md`, section "Study 10").

Rule "must not fall", 300 guard samples, 527 edits on 40 models. Harmful: at least one of the four metrics falls by 1 point or more.

| Guard metric | Harmful accepted, natural data | Useful accepted, natural data | Harmful accepted, 20:1 data | Useful accepted, 20:1 data |
|---|---|---|---|---|
| Accuracy | 7.1 | 96.8 | 15.2 | 93.0 |
| Balanced accuracy | 4.3 (p < 0.001) | 94.9 (p = 0.001) | 18.6 (p = 0.10) | 90.4 (p = 0.75) |
| Macro F1 | 4.6 (p = 0.019) | 96.8 (p = 1.00) | 13.7 (p = 0.98) | 93.5 (p = 0.85) |
| MCC | 6.9 (p = 0.71) | 95.4 (p = 0.003) | 14.9 (p = 0.98) | 92.4 (p = 0.75) |
| All four | 3.0 (p < 0.001) | 93.1 (p < 0.001) | 5.5 (p < 0.001) | 85.1 (p < 0.001) |

Real edits (41 runs with a commit): "all four must rise" refuses the two wrong edits (r13, r22) and accepts the other 39. Run r22 raised accuracy by 10.3 points
and lowered balanced accuracy by 9.8 points; the accuracy guard accepted it.

Limits: the tests of "all four" (`combo10.py`, `fair10.py`) and the rivals in four metrics (`rivals10.py`) were added after the first results were seen. No new blind
run was made with the new guard. `anatomy10.py` and `d1layers.py` make the data of the figure that shows each defect inside the model.
