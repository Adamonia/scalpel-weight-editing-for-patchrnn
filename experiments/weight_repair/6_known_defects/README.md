# 6. Known defects, defect known to the editor
Question: how much does a direct weight edit repair models with documented defects? 30 models, 7 guard rules on 402 edits. Plan: `PLAN5.md`. Results: `results5.txt`.

**Case A (photos) is withdrawn.** The activation ReLU6 was replaced by ReLU during conversion. This damaged the models and made the references too
low (for example EfficientNet-Lite0 unrounded 60.5 % instead of 85.8 %). Use case P of study 8. Cases B, C, D and E are not affected.

| Case | Defect | Original | Scalpel | Fine-tuning, 300 labels |
|---|---|---|---|---|
| B, images, 5 seeds | long-tailed training | 74.5 | 83.5 (all p < 0.001) | 83.8 (1 of 5 seeds differs, p = 0.007) |
| C, spectrogram, 5 seeds | averaged networks | 57.3 | 77.6 (all p < 0.001) | 85.9 (all p < 0.05) |
| D, text, 9 models | new classes learned later | 57.9 | 71.0 (all p < 0.001) | 81.4 (all p < 0.05) |
| E, waveform, 5 seeds | new recording line | 39.6 | 50.1 (all p < 0.001) | 61.4 (all p < 0.05) |

Accuracy in % on sealed data. Exact McNemar tests, Holm-corrected; Scalpel is compared with the original, fine-tuning with Scalpel.
The guard-rule comparison used all cases, case A included; repeat it with case P before it is published.
