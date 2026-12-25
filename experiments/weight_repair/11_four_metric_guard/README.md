# 11. Round 4: new sessions with the four-metric guard rule
Plan: `PLAN.md`, section "Study 11", fixed before the first session. 30 sessions: 10 models that no agent had examined x 3 agents. A commit is accepted only if accuracy,
balanced accuracy, macro F1 and MCC all increase on the guard part (300 samples).

| Agent | Mean accuracy gain, 7 defective models | p (fixed order: Opus, Sonnet, Haiku) | Significant gains | Cause named (yes / partly / no) | Healthy models changed |
|---|---|---|---|---|---|
| Opus | 16.1 | 0.016 | 7 of 7 | 6 / 1 / 0 | 1 of 3 |
| Sonnet | 8.9 | 0.063 | 5 of 7 | 3 / 2 / 2 | 0 of 3 |
| Haiku | 2.2 | not tested (0.50) | 2 of 7 | 2 / 3 / 2 | 0 of 3 |

Guard: in all 15 sessions with a commit, all four metrics also increased on the holdout part (before: 2 of 41 commits were wrong; Fisher p = 1.00, so no proof of a difference).
The rule refused one commit (run t08) that the accuracy rule would have accepted. On the holdout part this edit would have increased accuracy by 10.7 points and balanced accuracy by
0.3 points. The refusal was thus a cost, not a benefit.

Not run: the 10 sessions with claude-fable-5-2 (no usage credits). Rule breaks: runs t11 and t12 used gradients with respect to the inputs in one analysis script; runs t06, t07, t08 and t14
listed the file names of the study folder before they read the rules. Interruptions (usage limit, memory) are listed in the plan.
