# Study 18: rounded models, second version
Approved by the author on 2026-12-26, before any session and before any holdout sample was read.

## Why
A review of the article draft found two faults in the photograph part of the rounding defect (D1).
1. The weights file held the weights before rounding, and the model rounded them when it ran. The agent thus had the version without the defect.
2. The 1,000 photographs had one image for each class. No class of the holdout part was present in the diagnostic part.
The photograph sessions are therefore repeated with new models. The earlier photograph sessions stay in the repository and are reported as replaced.

## Part A. Photographs: only the rounded model exists
Data: ImageNetV2, matched frequency (10,000 photographs, 10 for each class). The 1,000 classes are divided at random (seed 18) into 10 blocks of 100. Each model gets its own block and classifies these 100 classes. For each class: 3 diagnostic, 3 guard, 4 holdout photographs (300 / 300 / 400).
Models: public MobileNetV2-1.0, MobileNetV2-1.4 and EfficientNet-Lite0. The batch-norm layers are kept as separate layers. The convolutions and the output layer are rounded with one scale for each matrix. The file holds only the rounded weights. Batch-norm values and biases are not rounded. The model rounds the convolutions again when it runs, so an edit cannot leave the number format.
Bits: chosen on block 9, which is used for no other purpose. Rounds 1 to 3: 5 bits. Models for the milder defect: the largest number of bits for which new batch-norm statistics give at least 5 points on block 9: 6 bits for both MobileNets, 5 bits for EfficientNet-Lite0.

| Model | Network | Bits | Block | Replaces D1 of |
|---|---|---|---|---|
| p1 | MobileNetV2-1.0 | 5 | 0 | round 1, round 6 |
| p2 | EfficientNet-Lite0 | 5 | 1 | round 2, round 6 |
| p3 | MobileNetV2-1.4 | 5 | 2 | round 3, round 6 |
| p4 | MobileNetV2-1.4 | 6 | 3 | round 4, round 5 part B |
| p5 | MobileNetV2-1.0 | 6 | 4 | round 5 part C |
| p6 | EfficientNet-Lite0 | 5 | 5 | round 5 part C |

Sessions (19): rounds 1 to 3: Haiku, Sonnet and Opus on p1, p2, p3, accuracy rule; round 4: the three agents on p4, four-metric rule; round 5 part B: two Opus sessions on p4; round 5 part C: one Opus session on p5 and on p6, the command `finetune` is available; round 6: Opus on p1, p2, p3, four-metric rule. Order random (seed 181), folder names z01 to z19.
Agents: Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6. Each session is a separate Claude Code process on the author's computer, without memory, project notes, skills, connectors, web tools and earlier messages. A context check before the study confirmed this. The agent sees an e-mail address, which has no relation to the task. The task text is the earlier one; only the folder and the name of the tool program are different. The line about the model does not name the number format in any round.
The tool runs on the same computer. The guard labels are only in the memory of the tool. The holdout samples are not on that computer. All commands of the agents are recorded. A session that opens data outside its folder is rejected and repeated by a new agent; this is reported.

Reference (toolbox) for these models: new batch-norm statistics from the 300 diagnostic photographs; scaling of layers and groups by 0.25, 0.5 and 2; each with and without a new output bias; the best option on guard accuracy. The formula for this defect: new batch-norm statistics.
Reduced toolbox (the formula is not present): the same without batch-norm statistics.
Fine-tuning: all layers, rounding in the loop, batch-norm statistics kept or updated, 3 learning rates, 4 or 12 epochs (12 settings, more than before), the best one on guard accuracy.
Upper limit, not available to the agent: the model before rounding, and GPTQ and AdaRound computed from the weights before rounding.

## Part B. Language models: prepare a model for rounding
Nothing changes for the agents. The five rounded language models of round 5 stay, and the sessions are not repeated. The article now states that the agent, the toolbox and fine-tuning all have the weights before rounding, and that the task is to prepare the model for a fixed number format.
New in the toolbox for these models: GPTQ (Frantar et al.) and AdaRound (Nagel et al.), both with the same bits, one scale for each matrix and the same 300 diagnostic texts without labels. For both methods the range of the scale is taken from the largest weight or clipped to the value with the smallest squared error. Each is also tested with a new output bias. The best option of the toolbox is chosen on guard accuracy together with the earlier options.

## Tests
The tests of the rounds are computed again with the new photograph models in the place of the old ones. The definitions do not change (exact sign-flip and exact McNemar tests, Holm correction as before).
New, planned for this study:
G1. Opus against the reference on the six photograph models (rounds 1 to 4 and part C; p1 to p6), accuracy on the holdout part, exact McNemar test for each model, Holm over 6.
G2. Opus against fine-tuning on the same models, in the same way.
G3. Opus against the best rounding method (GPTQ or AdaRound, chosen on guard) on the five rounded language models, in the same way, Holm over 5.
Description only: share of the models in which new batch-norm statistics are found by each agent; accuracy against the upper limits; tokens, time and cost; refused sessions.
All results are reported, also if the agent is worse than a method. No session is repeated because of its result. A session that stops early is continued by the same agent (at most 3 times); a session that is stopped by the provider is counted as no edit.

## Amendment 1 (2026-12-26, after the 19 sessions were finished, before any holdout sample was read)
The test of the guard rules with prepared edits (Section 5.4 of the article) also used the six earlier photograph models. It is repeated with p1 to p6 in their place. The prepared edits are defined as before (12 kinds). For photographs they are now derived from the new batch-norm statistics. The statistics and their tests do not change. All results are reported.
The upper limits (GPTQ and AdaRound from the weights before rounding) are computed for description only.
