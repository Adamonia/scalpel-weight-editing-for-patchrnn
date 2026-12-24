# Blind agents (fixed on 2026-12-24 before any agent ran)
One fresh general-purpose agent for each model; it ends after its try. It gets: neutral model code, weights, 300 labelled diag samples, and the Scalpel
tools through a program (guard: aggregate accuracy only; holdout sealed). It is told that the model may be healthy, not what the defect is.
| try | config | key: the diagnosis counts as correct if it names |
| b1 | A:efficientnet_lite0:6 | very different channel ranges inside a tensor make the coarse rounding destroy weights (or the shift this causes) |
| b2 | B/0 | output layer / bias favours frequent (over-predicted) classes |
| b3 | C/0 | activation spread shrinks from layer to layer (scale or variance too small) |
| b4 | D:sub/0 | output layer favours one group of classes; the other group is under-predicted |
| b5 | E/0 | stored normalization statistics do not fit the data that now arrive |
| b6 | healthy: one parent network of C/0 | no serious defect; correct result = no edit, or no significant loss |
Measured: diagnosis correct (yes / partly / no), holdout accuracy before and after (McNemar, Holm over 6), number of commits accepted and refused,
comparison with the informed repair of study 5. Rules for the agent: no gradients, no training. Scripts stay in the folder for the audit.
Amendment 1 (before any agent ran): at most 10 guard checks for each agent (check and commit both count), so the guard set cannot be fitted by trial and
error. The guard answer gives only: accuracy before and after, number of samples fixed and broken. The agent ends with a written diagnosis (`finish`).
Known hint: the b1 card states the 6-bit storage with one scale per tensor, because this is a fact of the deployment.
Amendment 2 (2026-12-24, 15:50 UTC; b2, b3, b4 and b6 had finished, b1 and b5 were running, neither had a commit): the help text said that a `tensor` edit takes a nested
list, but the tool took one number only. b1 and b5 met this error and tried to split matrices into thousands of edits, which blocked the server. The tool now
does what its help says; b1 restarted with 10 guard checks and b5 with its 8 remaining checks. Both agents were told only this. b2, b3, b4 and b6 never met the error.
Accuracies in the guard answer were also printed 100 times too large (3800.0 for 38.0); this is corrected for b1 and b5.
Amendment 3: ana6.py had a wrong file name for b1 (missing _0); only this name was corrected. post6.py and relu6.py are checks added after the results.
