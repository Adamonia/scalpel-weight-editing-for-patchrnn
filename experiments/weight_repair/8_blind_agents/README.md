# 8. Blind agents: seven defects, three agent models
Question: can an LLM agent find and repair a defect that nobody names, over different data types, and does this depend on the agent model?
Plan, scoring key and amendments: `PLAN7.md` (notes were added to its end during the runs; the hashes of each version are in `FREEZE7.sha`).

## Part A. Informed repairs (defect known to the editor), 16 models
Mean accuracy in % on sealed data. p-values for each model (exact McNemar, Holm): `results7a.txt`.

| Case | Defect | Original | Scalpel | Fine-tuning, 300 labels | Output bias only | Reference |
|---|---|---|---|---|---|---|
| P, photos, 3 pretrained models, 6 and 7 bits | unequal channel ranges | 35.0 | 72.2 (6 of 6, p < 0.001) | 61.8 (Scalpel better in 5 of 6, p <= 0.01) | 38.9 (Scalpel better in 6 of 6, p < 0.001) | one scale per channel 83.4, better than Scalpel in 6 of 6, p < 0.01 |
| F, table, 5 seeds | leaky column (call duration) | 58.9 | 73.6 (5 of 5, p < 0.001) | 73.7 (mixed: 1 better, 1 worse, 3 equal) | 72.9 (mixed: 2 better, 1 worse, 2 equal) | - |
| G, graph, 5 seeds | the graph has grown since training | 78.1 | 87.0 (5 of 5, p < 0.001) | 82.9 (Scalpel better in 5 of 5, p < 0.001) | 77.7 (Scalpel better in 5 of 5, p < 0.001) | - |

## Part B. Blind agents, 10 models x 3 agent models = 30 runs
Accuracy in % on sealed data. The p-value compares with the original (McNemar, Holm over the 21 broken runs). Full table: `results7.txt`.

| Model | Original | Haiku | Sonnet | Opus | Output bias only |
|---|---|---|---|---|---|
| d1 photos, MobileNetV2-1.0, 6 bits | 13.5 | 13.5 (p = 1) | 72.8 (p < 0.001) | 77.2 (p < 0.001) | 17.8 |
| d2 images, long tail | 76.0 | 76.0 (p = 1) | 76.0 (p = 1) | 82.9 (p < 0.001) | 82.9 |
| d3 spectrogram, averaged networks | 52.8 | 52.8 (p = 1) | 52.8 (p = 1) | 64.0 (p < 0.001) | 70.9 |
| d4 text, new classes | 55.6 | 55.6 (p = 1) | 76.1 (p < 0.001) | 66.0 (p < 0.001) | 78.4 |
| d5 waveform, new line | 41.0 | 45.1 (p = 0.2) | 43.8 (p = 0.6) | 47.9 (p < 0.001) | 48.0 |
| d6 table, leaky column | 57.4 | 70.5 (p < 0.001) | 70.5 (p < 0.001) | 73.4 (p < 0.001) | 72.1 |
| d7 graph, grown | 70.1 | 87.5 (p < 0.001) | 87.5 (p < 0.001) | 87.5 (p < 0.001) | 68.4 |
| Cause named (blind grader): yes / partly / no | | 3 / 2 / 2 | 4 / 1 / 2 | 7 / 0 / 0 | |
| Healthy models left alone | | 3 of 3 | 3 of 3 | 2 of 3 | |

Mean gain: Haiku 4.9, Sonnet 16.1, Opus 18.9 points. Pairs of agent models do not differ significantly with 7 models (Opus - Haiku p = 0.094,
Sonnet - Haiku p = 0.63, Opus - Sonnet p = 0.63; exact sign-flip test, Holm). Against zero: Opus p = 0.016, Sonnet p = 0.062, Haiku p = 0.25.

## Reading
1. Opus named the cause and repaired the model in 7 of 7 cases.
2. A script that only shifts the output bias (it uses the class shares of the 300 labels) is as good as Opus or better in d2, d3, d4 and d5. The
   edits inside the network are necessary in d1 and d7, and give a small gain in d6 (73.4 against 72.1, p = 0.03).
3. The only edit of a healthy model (r13, Opus) passed the default guard, because the guard accuracy did not change (80.3 to 80.3). On sealed data
   it lost 0.4 points (p = 0.0004). The rule "must rise" refuses this edit and accepts all 15 other commits (`post7.txt`, check added after the results).
4. On d1 the Opus repair (77.2) does not differ from one scale per channel (79.0, p = 0.35). It is below the unrounded model (82.5, p = 0.0001).

## Limits
- One run for each pair of model and agent model. d7 uses the seed with the largest loss (stated in the plan).
- The agents could see the last message of the user in the main chat and a one-line list of notes. These texts name no defect, but they say that models with known errors are studied.
- Two scripts of agents were stopped by the memory limit of the machine. r26 was interrupted by a restart and continued by the same agent.
- The photo set has 1,000 images (400 sealed), probably from the ImageNet training set.
- `audit.txt` lists the files that were opened outside the run folders; all belong to the programs of the study.
- Data and weights are not in the repository: ImageNet sample images, Fashion-MNIST, FSDD, Leyzer, UCI Bank Marketing, PubMed (Planetoid), timm weights.
  The scripts keep the absolute paths of the machine that ran them.
