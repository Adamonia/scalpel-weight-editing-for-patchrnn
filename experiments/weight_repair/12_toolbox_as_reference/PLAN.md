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

# Study 9: rounds 2 and 3 (fixed on 2026-12-24 after round 1 was analysed and before any new run)
60 new blind runs: 10 models x 3 agent models x 2 rounds. Same rules, tool, guard (10 checks, "must not fall") and key as part B. New models, chosen by a fixed list (next unused seeds):
| | d1 | d2 | d3 | d4 | d5 | d6 | d7 | h1 | h2 | h3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Round 1 (done) | MobileNetV2-1.0 | 1 | 1 | word/1 | 1 | 0 | 0 | 2 | 1 | 1 |
| Round 2 | EfficientNet-Lite0 | 2 | 2 | subword/1 | 3 | 2 | 2 | 0 | 0 | 0 |
| Round 3 | MobileNetV2-1.4 | 3 | 3 | character/1 | 4 | 3 | 3 | 1 | 4 | 4 |
Only change of the prompt: the agent answers "done" at the end, because the diagnosis is stored in a file.
Confirmatory tests, on rounds 2 and 3 only (14 broken models for each agent model): (a) mean gain of each agent model against zero, and (b) the three pairs of agent
models, exact sign-flip over the 14 models, Holm within (a) and within (b); (c) share of named causes, exact McNemar over the pairs, Holm; (d) Opus against each rival (output bias only,
toolbox, fine-tuning, informed repair), exact sign-flip over the 14 models, Holm over 4. All three rounds together (21 models) are reported as a description, with
the same tests. Per run: McNemar, Holm over the 42 new broken runs. False repairs: number of commits on healthy models.
Secondary, fixed now: the rule "must rise" is applied to the guard values of every commit of the new rounds.
New rival "toolbox" (no LLM, all 21 broken models): a script tries (1) output bias only, (2) new batch-norm statistics from diag inputs, (3) for rounded models equalization, bias
correction, both, (4) each weight tensor and each group of tensors with the same name stem scaled by 0.25, 0.5, 2 (not for the photo models: run time), (5) removal of input
columns that are constant in diag; each of (2)-(5) also followed by (1). The option with the best guard accuracy is used; a tie goes to the first. Note: the author of the
toolbox knew the defects, so it is a strong rival.
Guard-rule test repeated: the photo models of case P replace case A, and cases F and G are added (24 + 16 = 40 models, the same 12 candidate edits and repair options for each model).
Note (run s05): the server of this run died (memory) before finish. The agent had written its diagnosis and had chosen no edit; the coordinator restarted the server and closed the run with this file. Nothing was changed.
Note (run s28): interrupted by a restart of the coordinator session at about 21:06 UTC; the same agent continued from its transcript.
Note (run s49): the server failed to start (memory), so the agent had no tool. After the repair the same agent was asked to continue; it was told only that the tool works now.
Note (run s49, end): the server died a second time (memory). The agent had decided twice against an edit; the coordinator closed the run with its diagnosis.
Rule break (run s04, Haiku, 2d6): one analysis script used gradients of the margin with respect to the inputs (no training). The run is marked; results are also given without it.

# Study 10: which metric should the guard use? (fixed on 2026-12-24, before any metric other than accuracy was computed)
Reason: all guard rules of studies 5 and 9 used accuracy. The author asked if MCC, macro F1 or balanced accuracy is better. This was not tested before.
Edits: the same 527 edits on the same 40 models. Metrics: accuracy, balanced accuracy, macro F1 (classes in truth or prediction), MCC (multi-class).
Rule shapes for each metric: must not fall / must rise / must rise by 1 point (0.01). Two combined rules: all four must not fall, all four must rise.
Truth: one half of the samples that are not diagnosis data; guard samples (300, and 100) are drawn from the other half. An edit is harmful if at least one of the four metrics falls by 1 point
or more on the truth half; useful if at least one rises by 1 point or more and none falls by 1 point or more. No metric is thus favoured by the definition. Second definition, as a check: each metric judges itself.
Two conditions: (a) natural class shares of the data (almost balanced, except D4); (b) unbalanced data: class shares fall geometrically from 20 to 1 in a random class order (10 orders, 20 guard draws each;
the truth half is resampled with the same shares). The photo models are left out of (b): one image for each class.
Tests: exact unit = model. For each shape, each metric against accuracy: harmful accepted, useful accepted; sign-flip over models (100,000 draws), Holm over 9 tests (3 metrics x 3 shapes) in each column.
Replay: the committed state of each agent run is judged on its own 300 guard samples by all rules. This is a description, because the agents worked under one rule.
Second part: gains of the 90 blind runs in all four metrics on the holdout; for each agent model the sign-flip test over the 14 confirmatory models, Holm over 12 tests (3 agent models x 4 metrics).

# Study 11: round 4 with the four-metric guard rule and a fourth agent (fixed on 2026-12-25 before any session of this round)
40 sessions: 10 models x 4 agents (Haiku, Sonnet, Opus, and claude-fable-5-2, the agent of the earlier article). One new agent for each session.
Guard rule: a commit is accepted only if accuracy, balanced accuracy, macro F1 and MCC all increase on the guard part, and accuracy does not decrease on the diagnostic part.
The agent sees the four metrics before and after the edit on both parts. 10 guard checks, as before.
Models: seeds that no agent has examined. Of the unused seeds the one with the lowest original accuracy is taken (as in round 1). d1 MobileNetV2-1.4, 7 bits; d2 B/4; d3 C/0;
d4 word/2 (word vectors on purpose: in round 1 the accuracy guard accepted a harmful edit there); d5 E/2; d6 F/4; d7 G/4; healthy: h1 E/3, h2 F/2, h3 G/2.
Less information for the agents: the task line of d1 does not name the number format any more (it is still visible in model.py, because the model needs it). The task forbids memory files and past chats.
A probe with one agent on 2026-12-25 showed what the starting software adds: messages of the author about the article and a list of memory files. No defect is named there. This cannot be switched off.
Primary test: mean accuracy gain over the 7 defective models against zero, exact sign-flip test, in a fixed order: Opus, Fable, Sonnet, Haiku. Each is tested at 0.05 only if the one before
is significant (the smallest possible p with 7 models is 0.016, so a Holm correction over 4 agents could never be significant).
Secondary: McNemar per session, Holm over the 28 defective sessions. Differences between agents are described with raw p-values, without a claim (6 pairs, 7 models: no power).
Guard: number of committed edits on healthy models; number of committed edits with a decrease of 1 point or more in any of the four metrics on the holdout part; commits that the new rule refused and
the old rule (accuracy must not decrease) would have accepted, with their holdout effect if it can be calculated. Comparison with 2 wrong edits in 41 sessions: Fisher test, description only.
Rounds 2 to 4 together (21 models, Opus, Sonnet, Haiku): description, because the guard rule differs. Rivals (toolbox, output bias, fine-tuning, known repair) for the 7 models as before.
Diagnoses are graded with the same key, without the name of the agent. Rule breaks and interruptions are reported, not replaced.
Note (before the round): one test of the server was made in folder t18 with trivial bias edits; its log and state were deleted. No agent took part.
Amendment (2026-12-25, before any session of round 4 had ended): the Fable sessions (t02 t04 t05 t13 t19 t22 t25 t26 t39 t40) could not start, because this model needs usage credits. No other model replaces it. The folders stay
unopened. The order of the primary test is now Opus, Sonnet, Haiku; Fable, if it is run later, is tested alone at 0.05.
Note (run t07, Opus, d6): the first command of the agent also listed the file names of the study folder (its start folder). No file was opened (see access log). The start folder of all later sessions is empty.
Note (runs t06, t08, t14, all Opus): as t07, one listing of the file names of the study folder in the first command, before the rule was read. No file was opened. Reported by the agents themselves.
Note (2026-12-25, 01:55 UTC): runs t09 t10 t15 t17 t18 t20 t21 t23 stopped at the usage limit of the account; the machine restarted. No edit or guard check had been made in them. The same agents are resumed from their transcripts, with a new tool server in the same state.
Note (run t21, Haiku, d3): the server died (memory) before finish. The agent had used no guard check and had written its diagnosis (no edit); the coordinator closed the run with this file. Nothing was changed.
Note (run t23, Sonnet, h1): as t21: server died (memory), no guard check used, diagnosis "healthy, no edit" already written; closed by the coordinator with this file.
Note (run t31, Haiku, d4): the agent reports that it created and deleted a one-minute reminder by mistake. No effect on the run.
Note (run t09, Opus, d1): the server died (memory) during the final test. The edit was committed and the diagnosis sent before; the final test was run from the saved state. Nothing was changed.
Rule breaks (runs t11, Sonnet, d6 and t12, Haiku, h2): one analysis script used gradients of the margin with respect to the inputs (no training). Marked; the result is also given without d6.

# Study 12: is the toolbox a fair rival? (fixed on 2026-12-25 before any result; the question came from the author after all sessions were known, so this is a check and not a confirmatory test)
The toolbox was written with knowledge of the seven repairs. An agent has no such list. "Leave-one-out" toolbox: for a model with defect k, every option that is the known repair of k is removed; all other
options stay. This imitates a defect that the author of the toolbox did not expect. Removed: d1 equalize, bias correction, both; d2 and d4 output bias; d3 and d7 all layer scalings; d5 batch-norm statistics;
d6 remove constant columns. Selection as before: best guard accuracy. Models: the 28 defective models of rounds 1 to 4. Tests: Opus minus leave-one-out toolbox, mean holdout accuracy, exact sign-flip: (a) rounds 2+3
(14 models, main), (b) all 28. Also shown: full toolbox, output bias only, fine-tuning. All results are reported, whatever they are. Also reported: which option was selected.
