# Study 7 (fixed on 2026-12-24 before any sealed result of these models was read)
## Part A. Informed repairs
Correction of study 5, case A: the activation ReLU6 was replaced by ReLU, which damaged the photo models. Here ReLU6 is kept (case P). Study 5 case A is withdrawn.
| Case | Data | Model | Known defect | Source | Repair options (one is chosen on guard) |
|---|---|---|---|---|---|
| P, 3 models x 7 and 6 bits | photos | EfficientNet-Lite0, MobileNetV2-1.0, MobileNetV2-1.4 | unequal channel ranges, one scale per tensor | Nagel et al. 2019 | clip-aware equalization (no labels), bias correction (no labels), both |
| F, 5 seeds | table (bank marketing, 63 columns) | 4-layer network | a leaky column: call duration is not known before the call | UCI data description; Moro et al. 2014 | remove the column, assume one of 5 values (chosen on diag) |
| G, 5 seeds | citation graph (PubMed) | 3-layer sum network | the graph has grown since training (10% of the edges) | Yehudai et al. 2021 | scale the neighbour weights (5 factors, chosen on diag) |
Split: 300 diag, 300 guard, rest sealed (P 400, F 3680, G 4000). Rivals: gradient fine-tuning on the 300 diag labels (settings chosen on guard);
P also one scale per channel, and the unrounded model. New generic baseline for every case: "output bias only" (a script that shifts the output bias until the mean
predicted probability of each class equals its share in diag, with one added count per class). Tests: exact McNemar per model, Holm over the 16 models.
Data preparation showed the mean accuracy of F and G on all unused rows (training log in this folder); no repair option was changed after that.

## Part B. Blind agents (fixed before any of these 30 runs)
10 models x 3 agent models (Haiku, Sonnet, Opus) = 30 runs, one fresh agent for each run, random folder names. Broken: d1 photos MobileNetV2-1.0 6-bit, d2 long-tailed images,
d3 merged networks, d4 new classes learned later (word vectors), d5 new recording line, d6 leaky column, d7 grown graph (seed 0, the seed with the largest loss: the
defect must be large enough to be found). Healthy: h1 waveform, h2 table, h3 graph. Rules, tool and prompt as in the pilot (study 6), with the tool help corrected; the
same prompt for all, only the folder name differs. 10 guard checks. The holdout is read once, by `finish`.
Scoring key, diagnosis: d1 unequal channel ranges make the shared 6-bit grid destroy weights / d2 output favours over-represented classes / d3 activation spread or scale shrinks
through the layers / d4 output layer favours one group of classes over another / d5 stored normalization statistics do not fit the data that arrive / d6 the call-duration
column carries training information that is constant at use / d7 neighbour sums are too large for the learned weights (more edges than in training) / h1-h3 healthy.
yes = named; partly = the symptom or the right layer, wrong or missing cause; no. Diagnoses are graded without the name of the agent model.
Outcomes. (1) holdout change per run, McNemar, Holm over the 21 broken runs; (2) healthy runs: edits committed and holdout change; (3) diagnosis grade; (4) mean gain over
the 7 broken models for each agent model, compared in pairs by the exact sign-flip test over 7 models (Holm over 3 pairs; low power, stated); (5) against the rivals of part A
and study 5: informed repair, fine-tuning on 300 labels, output bias only.
Audit: every script is searched for gradients, downloads and outside paths; a watcher logs every opened file outside the running folders. A run that breaks a rule is
reported and marked, not replaced. A run that ends without `finish` is finalized with its committed edits.
Amendment B1 (before any run): the prompt text of the pilot is stored as TASK.md in each run folder; the agent is told to read and do it.
Note (run r26): the session of the coordinator restarted at 18:55 UTC; the same agent was resumed from its transcript, with the same tool state. One earlier machine note told it about a memory shortage. No hint about the model was given.
