# 9. Blind agents, rounds 2 and 3 (confirmatory), toolbox rival, guard rules on 40 models
Plan: `PLAN7.md`, section "Study 9", fixed before the first new run. 60 new runs: 10 new models x 3 agent models x 2 rounds.

| Agent model | Mean gain, 14 defective models | p against zero | Significant repairs | Cause named | Healthy models changed |
|---|---|---|---|---|---|
| Haiku | 1.8 | 0.50 | 2 of 14 | 5 of 14 | 0 of 6 |
| Sonnet | 14.7 | 0.016 | 8 of 14 | 5 of 14 | 0 of 6 |
| Opus | 22.2 | < 0.001 | 14 of 14 | 12 of 14 | 0 of 6 |

Opus against Sonnet: p = 0.001; against Haiku: p < 0.001 (exact sign-flip over models, Holm). Opus against the toolbox (73.8), fine-tuning (74.2),
the informed repair (71.9) and output bias only (64.3): mean 75.4, no significant difference (p = 1.00, 1.00, 0.34, 0.34).

Files: `results9.txt` (all runs and tests), `grades9.txt` (blind grades), `results40.txt` (40 informed repairs, one Holm group),
`results_guard9.txt` (7 rules, 527 edits, 40 models), `toolbox.log` (rival without an LLM).

Deviations: run s04 used input gradients in its analysis (not allowed; without it the conclusions are the same). Runs s05, s28 and s49 were
interrupted by failures of the machine; they were continued by the same agent or closed with its own diagnosis. Run s51 read the log of its own
command outside its folder.
