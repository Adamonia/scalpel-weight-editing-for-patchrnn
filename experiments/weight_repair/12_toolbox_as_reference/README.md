# 12. The toolbox is a reference, not a rival
The toolbox contains the repair formulas of all seven defects. An agent does not have them. The full toolbox is thus a reference for a good repair and not a fair competitor.
To measure the value of this knowledge, the repair that belongs to the present defect was removed from the toolbox (plan: `PLAN.md`, section "Study 12").

| 14 models of rounds 2 and 3 | Mean accuracy | Opus minus method | p (sign-flip) |
|---|---|---|---|
| Opus, without a hint | 75.4 | | |
| Full toolbox (reference) | 73.8 | +1.6 | 1.00 |
| Toolbox without the right repair | 61.4 | +14.0 | 0.003 |

Without D1: +4.3 points, p = 0.012. All 28 models of rounds 1 to 4: +11.1 points, p < 0.001. Per model (28): Opus better in 17, worse in 3.
Limits: this check was planned after the sessions, so it is not confirmatory. In D3, D5 and D6 the reduced toolbox loses little, because an output-bias shift hides these defects.
Fine-tuning on the same 300 labels also has no prior knowledge, and it reaches the same mean accuracy as Opus (74.2).
