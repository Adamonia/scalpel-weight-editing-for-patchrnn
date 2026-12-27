# Weight repair (article 2 and its pilots)

All studies here belong to the second article or to its pilots. The experiments of the first article are listed in `../README.md`.
The column "In article 2" says where the article uses a study.

Question of this group: can models with known defects be improved strongly by direct edits of their weights, in any layer, and can an LLM agent
find such a defect by itself? The studies follow each other; each one answers a question that the study before it left open.

| Folder | In article 2 | Question | Result |
|---|---|---|---|
| `1_meaning_pilot` | Pilot, not used | Can word meaning be written into a frozen classifier? | Yes on small models. |
| `2_editability` | Pilot, not used | Which text representation allows this? | Large gain over the original; a dictionary at the input is almost as good for subwords (p = 0.48). |
| `3_write_then_tune` | Pilot, not used | Does an edit before fine-tuning save labels? | No (negative result). |
| `4_guard_rules` | Pilot, not used | Which guard rule filters wrong edits? | "Must rise" accepts far fewer harmful edits than "must not fall", but it loses useful edits. |
| `5_agents_and_targeted_guard` | Pilot, not used | Do targeted labels help the guard? What do agents propose? | Fewer harmful edits than random labels with "must not fall"; all agents chose the same edit. |
| `6_known_defects` | Known repairs | Can documented defects be repaired, over all layers? | Yes, 24 of 24 valid models; the photo case is withdrawn. Fine-tuning with 300 labels is often better. |
| `7_blind_pilot` | Pilot, not used | Can an agent find a defect that nobody names? | Pilot: 5 of 5 broken models improved (p < 0.001), the healthy one untouched. |
| `8_blind_agents` | Round 1 | The same with three agent models, and with tables and graphs | Opus 7 of 7 causes named and models improved, Sonnet 4 and 4, Haiku 3 and 2. An output-bias script is as good or better in 4 of 7 cases. |
| `9_rounds_2_and_3` | Rounds 2 and 3 | Does the result hold on new models, with the tests fixed before? Is the agent better than an automatic toolbox? Which guard rule is best on 40 models? | Opus 14 of 14 repaired (p < 0.001), better than Sonnet and Haiku (p <= 0.001). Not better on average than the toolbox or fine-tuning (p = 1.00). |
| `10_guard_metrics` | Guard comparison | Is accuracy the right metric for the guard? | No single metric is the best. All four metrics together accept the fewest harmful edits (3.0 % against 7.1 %, p < 0.001), but also fewer useful edits. |
| `11_four_metric_guard` | Round 4 | Does the four-metric guard rule work in new sessions? | Opus 7 of 7 repaired (p = 0.016). All 15 committed edits improve all four metrics on the holdout part. The rule also refused one useful edit. |
| `12_toolbox_as_reference` | Reference | Is the toolbox a fair rival? | No, it knows the formulas. It is now a reference. Without the right formula it reaches 61.4 %, Opus 75.4 % (p = 0.003). |
| `13_closeness_to_reference` | Reference | How close is the agent to the reference? | It reaches 108 % of the reference gain, 94 % without D1. Fine-tuning is better without D1. |
| `14_language_models` | Round 5 | Is the result repeatable? What does the agent choose if training is allowed? Does it work on language models? | 13 of 13 repeats improve the model. Free choice: 80.0 %, fine-tuning 77.5 % (Holm p = 0.076). 12 language models: 45.6 to 70.6 % (p < 0.001), far ahead for rounding, behind the output bias and fine-tuning for the other defects. |
| `15_four_metric_guard_all_models` | Round 6 | Does the four-metric rule also work on the models of rounds 1 to 3? What does it cost? | 21 of 21 repaired, 0 of 21 edits wrong (accuracy rule: 2 of 22, p = 0.49), no loss of gain (+0.9 points, p = 0.50). |
| `16_language_models_three_agents` | Round 7 | Can Sonnet and Haiku do the same on the language models? | Opus 70.6 %, Sonnet 62.6 % (p = 0.002), Haiku 48.3 % (p < 0.001). Sonnet is as good for rounding, but misses the other two defects. |
| `17_pilot_rounding_without_originals` | Pilot, not used | Can a rounded model be repaired if the weights before rounding are not in the file? | Pilot: yes, new batch-norm statistics restore most of the accuracy. |
| `18_rounded_models_second_version` | Rounds 1 to 6, D1 | The photograph sessions again, with models that exist only in rounded form; GPTQ and AdaRound added for the language models | Opus names the rounding and repairs all 6 models (+33.5 points), equal to the reference and to fine-tuning. For the rounded language models it reaches the level of GPTQ and AdaRound in 4 of 5. These sessions replace the photograph sessions (D1) of studies 8, 9, 11, 14 and 15; with them, Opus gains 18.4 points in the confirmatory rounds (p < 0.001) and reaches 96 % of the reference gain. |
| `19_published_models_pilot` | Pilot, not used | Pilot without agents: do four published text classifiers still show their documented faults? Exploratory, no plan fixed before | The faults are present. A natural language inference model calls 91.4 % of the wrong HANS pairs an entailment. A sentiment model gives a probability of 0.02 to 1.00 for the same sentence with another country; one value for the 40 country vectors removes this and keeps the SST-2 accuracy (91.1 %). A toxicity model is right on 76.5 % of the harmless sentences about groups; a crude edit of the word vectors gives 99.4 %, but the other sentences fall from 50.7 to 38.3 %. |
| `20_published_models` | Round 8 | Does an agent also find and repair faults that nobody planted, in published text classifiers? Planned before the sessions | Partly. Opus improves 5 of 8 models significantly, but the planned main test is not significant (+5.6 points on average, Holm p = 0.19). Fine-tuning gains 13.6 and a new output layer 10.1 points. Opus names the documented fault in 4 of 8 models, Sonnet in 1, Haiku in 0. Sonnet repairs the negation fault with two neurons (73.7 to 92.5 %), but this gain belongs to the sentence patterns of the templates: on SST-2 the accuracy falls from 91.1 to 88.8 %, and it also falls after fine-tuning (89.4 %) and after a new output layer (85.4 %). No healthy model was edited. |
| `21_few_labels_pilot` | Appendix D only | Is there room for an advantage over fine-tuning with only 30 labels, or with training samples that the agent writes? Pilot | No. Fine-tuning with 30 labels still gains 19 and 30 points in the first two models, so the pilot was stopped. 15 of 16 agents that had to write training samples were stopped by the provider. |

The values for D1 in the rows of studies 8 to 15 belong to the first version of the photograph models. The article uses the values of study 18.

The operations `edit_vector` and `edit_layers`, and lists in `edit_tensor`, came from these studies and are in the branch `tool`.
