# Experiments

This branch holds the experiments of two articles. This file lists all of them and says which article each one belongs to.

| Part | Article | Subject | Where |
|---|---|---|---|
| [A](#a-article-1-security-patch-classifiers) | Article 1, [arXiv:2612.17823](https://arxiv.org/abs/2612.17823) | One defect (word vectors that training never changed) in security-patch classifiers | `../study/`, `../results/` and all folders here except `weight_repair/` |
| [B](#b-article-2-unknown-defects-in-many-kinds-of-models) | Article 2, in preparation | Unknown defects in models for images, sound, text, tables and graphs | `weight_repair/`, studies 6, 8 to 16, 18, 20 and 21 |
| [C](#c-pilots-that-are-in-neither-article) | None | Pilots that led to article 2 | `weight_repair/`, studies 1 to 5, 7, 17 and 19 |

## A. Article 1: security-patch classifiers

Article: "Representing Unseen Tokens by Direct Weight Editing: An LLM-Agent Study on Security-Patch Classifiers". Models: 12 classifiers of the PatchRNN archive and 50 new Transformers.
Agent: `claude-fable-5-2`. The commands, the data and the tables of the rounds are in the README of the repository root.

The three rounds of agent sessions:

| Folder | Question | Result |
|---|---|---|
| `../study/` (rounds 1 and 2), tables in `../results/` | Can an agent improve the 12 models by edits of their weights? Round 1 uses the guard metric MCC, round 2 uses F1. | Tables in the README of the repository root. The word vectors of tokens that were never seen in training add noise. |
| `../study/round3/` | Does one fixed recipe work for all 12 models? Each row of the word vectors is multiplied by c/(c+3), c = training count. | The largest gains are in models with few attention heads (M3 +2.33 F1, M4 +1.50). |

The studies after the rounds:

| Folder | Question | Result |
|---|---|---|
| `controls` | Is the gain of the zero edit real? Placebo rows, threshold only, least-squares head, imputation, 50 splits, Holm correction. | Real for M3 and M4 after correction (round 2 edit). M8 and M13 beat the placebo only. |
| `m6_m7_input` | Can M6 and M7 be repaired by a change of the input format without training? | No. Normal tokenization makes both models worse. |
| `fresh_noise` | Is the gain a property of the architecture or of one random start? 30 fresh random draws for the untrained rows. | Part of the pattern is luck of the start. The link to the head count is weak with one model per architecture. `retrain_kit` tests this with 50 models. |
| `stage_trace` | Where does the larger noise-to-signal of M3, M4 and M13 come from? | It appears before the classifier, in the pooled message vector. The cause is not found with one model per architecture. |
| `retrain_kit` | Train a grid of 10 architectures (1, 2, 4, 8, 16 heads; 1 and 2 layers) with 5 seeds each. Compare architecture and seed effects, test the mechanism, apply the round 3 recipe. | The zero edit raises F1 in all 50 models (mean +0.93). Each doubling of the heads lowers the gain by 0.185 points (exact permutation p = 0.0004). Noise travels through the attention weights. Round 3 adds +0.33 points over the zero edit. |
| `laser` | Does a deeper edit (low-rank copy of one weight matrix, LASER; pruning) improve any model, also the BERT-based ones? | No robust gain. 1,070 edited models; the 4 per-model choices that passed the guard gave holdout F1 changes of +0.11 to +0.32 points, with 95 % intervals that include zero. |
| `figures` | Scripts and images for the article. | Figures 0 to 10 and `NUMBERS.md`. |
| `tools` | Helper scripts that rebuild and check the models and run the earlier steps in order. | No results of its own. |

Before you run a script of part A:
- The paths come from the variables `SCALPEL_WORK`, `SCALPEL_ARCHIVE`, `SCALPEL_BUNDLE` (and `SCALPEL_PUB_TEMP`, `SCALPEL_RUNS`). The defaults are folders of the repository (see the root `README.md`). The shell scripts use `PYTHON` for the Python command.
- Model weights, cached logits, bundles and the dataset are not in the repository. Some files named in the reports (for example `logits_M*.npz` or `margins_M*.npz`) are not in `out/`.
- Each folder has its code, a short `README.md` and results in `out/`. The reports in `out/` are the result files to read. The json and csv files next to them hold the numbers.

## B. Article 2: unknown defects in many kinds of models

Question: can an LLM agent find a defect that nobody names, and repair it by edits of the weights?
Agents: Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6. The article reports 253 sessions in eight rounds. All folders are in `weight_repair/`.

Agent sessions:

| Round | Study | What it tests | Sessions | Result |
|---|---|---|---|---|
| 1 | `8_blind_agents` | Development: three agents, 7 defective and 3 healthy models | 30 | Opus improves all 7 models. |
| 2 and 3 | `9_rounds_2_and_3` | The confirmatory test on new models | 60 | Opus improves 14 of 14 models (+18.4 points, p < 0.001), Sonnet 8, Haiku 4. |
| 4 | `11_four_metric_guard` | The guard rule with four metrics on new models | 30 | Opus improves 7 of 7 models (+13.1 points, p = 0.016). |
| 5 | `14_language_models` | Part A: language models. Part B: repeated sessions. Part C: free choice between edits and training. | 43 | A: 45.6 to 70.6 % (p < 0.001). B: all 13 completed repeats improve the model. C: 79.1 %, fine-tuning alone 77.8 % (p = 0.076). |
| 6 | `15_four_metric_guard_all_models` | The four-metric rule on the 30 models of rounds 1 to 3 | 30 | 21 of 21 defective models improved, no wrong edit. |
| 7 | `16_language_models_three_agents` | Sonnet and Haiku on the language models | 30 | Sonnet 62.6 %, Haiku 48.3 %, Opus 70.6 %. |
| 8 | `20_published_models` | Published text classifiers with faults that nobody planted | 30 | Opus improves 5 of 8 models (+5.6 points on average, not significant, p = 0.19). Training on the same labels gains more. |

`18_rounded_models_second_version` replaces the 19 photograph sessions (D1 Rounding) of rounds 1 to 6. The numbers above include these new
sessions. The result files in the folders of the rounds still hold the first version, so their numbers for D1 are different.

Studies without agent sessions:

| Study | What it gives to the article |
|---|---|
| `6_known_defects` | The known repairs of the image, sound and text defects (D2 to D5). Its photograph case is withdrawn. The known repairs of the table and graph defects (D6, D7) are in study 8. |
| `10_guard_metrics` | The comparison of guard metrics and guard rules on 515 prepared edits. |
| `12_toolbox_as_reference` | The toolbox with all repair formulas, and the same toolbox without the right one. |
| `13_closeness_to_reference` | The scale: how close Opus comes to the reference with all formulas (96 % of its gain, with the sessions of study 18). |
| `21_few_labels_pilot` | A stopped branch. Appendix D of the article mentions only its stopped agents. |

## C. Pilots that are in neither article

These studies led to article 2. The article does not use their results.

| Study | Question | Result |
|---|---|---|
| `1_meaning_pilot` | Can word meaning be written into a frozen classifier? | Yes on small models. |
| `2_editability` | Which text representation allows this? | Large gain, but a dictionary at the input is almost as good for subwords (p = 0.48). |
| `3_write_then_tune` | Does an edit before fine-tuning save labels? | No. |
| `4_guard_rules` | Which guard rule filters wrong edits? | "Must rise" accepts far fewer harmful edits than "must not fall", but it loses useful edits. |
| `5_agents_and_targeted_guard` | Do targeted labels help the guard? | Fewer harmful edits than with random labels under "must not fall". |
| `7_blind_pilot` | Can an agent find a defect that nobody names? | 5 of 5 defective models improved. The healthy model was not changed. |
| `17_pilot_rounding_without_originals` | Can a rounded model be repaired without the weights before the rounding? | Yes for photographs. It led to study 18. |
| `19_published_models_pilot` | Do published text classifiers still show their documented faults? | Yes. It led to study 20. |

More details of parts B and C are in `weight_repair/README.md` and in the plan of each study (`PLAN*.md`).
