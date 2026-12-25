# 13. How close is the agent to the reference?
No new sessions. The results of study 12 are shown on another scale: 0 % is the defective model and 100 % is the full toolbox, which holds all repair formulas.
Everything here was calculated after the sessions. The p-values are not corrected.

| Rounds 2 and 3 | Share of the reference gain | Opus minus reference (95 % interval) | p |
|---|---|---|---|
| All 14 models | 108 % | +1.6 (-2.0 to +6.0) | 0.56 |
| 12 models without D1 | 94 % | -0.8 (-2.6 to +0.9) | 0.38 |

Weak points that this check shows:
- Without D1, fine-tuning is better than Opus: 4.1 points in rounds 2 and 3 (p = 0.054), 4.9 points in all rounds (p = 0.003).
- With the seven defects as units, the gain of Opus stays significant (p = 0.016). The advantage over the toolbox without the right formula does not (p = 0.062).

Run: `python closeness13.py` (about 3 seconds). It reads `../12_toolbox_as_reference/results12.json`.
