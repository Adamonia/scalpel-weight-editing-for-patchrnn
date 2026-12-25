# Study 14: language models, repeated sessions, a free choice of the repair, and the cost
The author approved this study on 2026-12-25 before any session. Agent: Claude Opus 5.6 (`claude-opus-5-6`) in all 43 sessions. No GPU: 2 processor cores, 8 GB of memory.
Guard rule in all parts: a commit is accepted only if accuracy, balanced accuracy, macro F1 and MCC all increase on the guard part, and accuracy does not decrease on the diagnostic part (round 4 rule).
300 diagnostic samples, 300 guard samples, at most 10 guard checks, the holdout part is read once. Folder names carry no information. One new agent for each session.

## Part B: repeated sessions (14 sessions, u01-u14). FIXED.
The seven defective models of round 4 are examined two more times. With round 4 there are three Opus sessions for each model under the same task text, tool and rule.
Change against the proposal: round 4 is used in place of round 2, because round 2 had another guard rule. Decided before any session.
Reported: the gain of each session, the standard deviation within a model, how often the cause is named, how often the gain is significant (McNemar, Holm over the 14 new sessions). No other test.

## Part C: a free choice between edits and fine-tuning (14 sessions, v01-v14). FIXED.
New models, two for each defect: MobileNetV2-1.0 and EfficientNet-Lite0 with 7 bits; B/5, B/6; C/4, C/5; D sub/2, char/2; E/5, E/6; F/5, F/6; G/5, G/6. No agent has examined them.
The tool has one more command: `finetune`. It trains a copy of the current model on the 300 diagnostic labels with the recipe of the earlier rounds (12 settings, 3 for the photograph models; the best one on guard accuracy).
The agent may use edits, fine-tuning, both, or nothing. The task gives no advice about the choice.
C1 (main test): accuracy of the agent minus accuracy of fine-tuning alone, exact sign-flip test over 14 models, two-sided.
C2: the same without the two photograph models. Holm correction over C1 and C2.
C3 (description): agent against the full toolbox and against output bias only; which way was chosen for which defect; McNemar for each model.
If the difference is not significant or negative, this is reported.

## Part A: language models (15 sessions, w01-w15). FIXED on 2026-12-25 before the first session of this part.
Texts: voice commands (Leyzer), English 193 intents and Spanish 167 intents. Models: RoBERTa-base (en, 124 million parameters), BETO (es, 110 million); layers 9-12 and the output layer were fine-tuned on 3,000 texts (or fewer, see l2).
SmolLM2-360M (362 million) and Qwen2.5-0.5B (494 million): only the output layer was trained.
Main group, 12 defective models:
- l1 rounding, one scale for each matrix, 5 bits: RoBERTa (two seeds), BETO, SmolLM2.
- l2 unbalanced training data (100 to 1): RoBERTa (two seeds), BETO (two seeds).
- l3 half of the classes learned later, two stored examples for each old class: RoBERTa (two seeds), BETO (two seeds).
Healthy: RoBERTa and BETO, one each. Outside the main group (description only): Qwen2.5-0.5B with 7 bits. It breaks (diag 34 % in place of about 82 %), but no published repair that was tried helps. It thus fails the entry rule.
Changes against the proposal, all before any session: the defect "average of separately trained networks" (two experts merged) was removed, because its published repair does not help (67.1 to 66.0 %). It is replaced by more models of the other defects.
SmolLM2 was first tried with 6 bits: 65.3 %, repaired 67.9 %. With 5 bits the damage is clear. Two healthy models in place of three, because one session is used for Qwen.
Entry rule: the published repair must give a significant gain (McNemar, holdout) for each model of the main group; the file results of this check are in out/A_*.json. The task card names neither the bits nor a defect; the bits are visible in model.py, because the model needs them.
Holdout: 2,000 texts (English), 711 (Spanish), 1,000 (SmolLM2, Qwen). Edits may be sent as .npy files, because the matrices are large.
A1 (main test): mean gain of the agent over the 12 models against zero, exact sign-flip test, two-sided. A2: the same without l1. Holm over A1 and A2.
Description: McNemar for each model (Holm over 12); share of the gain of the published repair; agent against fine-tuning on the 300 labels and against output bias only (raw p-values); causes named; healthy models changed.
Fine-tuning recipe: l2, l3: layers 9-12 and the output layer (learning rates 3e-5, 1e-4, 3e-4; 10 epochs), or the output layer only (1e-3, 3e-3, 1e-2; 30 epochs). l1: all layers with rounding in the loop (1e-5, 3e-5, 1e-4; 4 epochs).
SmolLM2: training of all layers does not fit into 8 GB; the last four layers and the output layer are trained. The best setting on guard accuracy is kept.

## Cost
Agent: tokens, tool calls and duration as reported by the program that runs the agents. Scripts of the agent: processor time and peak memory, sampled twice a second. Tool: processor time, duration and peak memory for each call.
Fine-tuning, toolbox and output bias: processor time, duration and peak memory for all settings together, on the same machine.
The energy use of the language model provider is not known and is not estimated. Durations are affected when several programs run at the same time; processor time is not.

## Rules
No session is repeated because of its result. An interrupted session is continued by the same agent or closed with its own diagnosis. Rule breaks are reported.
Diagnoses are graded with the key that was fixed for the earlier rounds, by an agent that does not know the round.
