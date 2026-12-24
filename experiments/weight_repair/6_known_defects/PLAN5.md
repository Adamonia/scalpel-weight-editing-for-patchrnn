# Study: known weight defects, repaired by direct edits of the whole network
Fixed on 2026-12-24 before any repaired model was scored.
| Case | Data representation | Model | Known defect (source) | Layers edited |
| A | RGB photos | pretrained MobileNetV2-1.0, MobileNetV2-1.4, EfficientNet-Lite0 (timm) | 8-bit per-tensor weights collapse: channel ranges differ (Nagel et al. 2019) | all convolutions + biases |
| B | grey-scale pixels (Fashion-MNIST) | residual CNN, 5 seeds | long-tailed training: small class weights for rare classes (Kang et al. 2020) | output layer |
| C | log-mel spectrogram (spoken digits) | 5-layer MLP, 5 seeds | averaged networks lose activation variance (Jordan et al. 2023) | all hidden layers |
| D | text as words, subwords, characters (Leyzer English) | Transformer, 3 seeds each | class-incremental training: output layer biased to new classes (Zhao et al. 2020) | output layer |
| E | raw waveform (spoken digits) | 1-D CNN with batch norm, 5 seeds | stale normalization statistics after a recording change (Schneider et al. 2020) | all normalization layers |
Every repair is a list of Scalpel edits, sent through a Scalpel session (diag / guard / sealed holdout). No gradients.
Metric: accuracy (B: balanced test set; D: macro F1 too). Test: McNemar on the holdout for each model.
Rival for B-E: gradient fine-tuning of all weights on the same diag labels; learning rate and epochs chosen on guard.
Rival for A: per-channel quantization (needs other hardware support).
Guard study: for each model a set of correct, partial, too strong, reversed, wrong-layer and random edits; truth = holdout effect;
rules: accept all, not-fall, rise, rise by 1 point, McNemar p<0.05, rise + no class loses more than 10 points (B-E), targeted (50 labels of changed answers).

## Amendment 1 (after diag images only; guard and holdout images not scored)
Case A: these checkpoints lose only 0-7 points at 8 bits. The collapse appears at 7 and 6 bits. Case A therefore uses 7 and 6 bits (6 configurations).
Repair for A is chosen on GUARD among: equalize, bias, both. Bias correction uses 100 unlabelled diag images.

## Amendment 2 (after diag of seed 0 only)
Case C: the average of 2 networks with 5 layers hardly breaks. Case C uses the average of 4 networks with 8 hidden layers (diag 61.7%, parents 91-93%).
Case D: 97 old intents, then 96 new intents with 2 stored examples for each old intent.
Splits: diag 300, guard 300; holdout: A 400, B 5000, C and E 900, D 4000. Repair options are chosen on diag, the final option and the fine-tuning settings on guard.

## Amendment 3 (after seeing holdout results of 27 models; exploratory additions)
- X1: fine-tuning of the rounded image networks on the 300 labelled diag images (straight-through rounding), lr 1e-5 / 1e-4 / 1e-3, 4 epochs, chosen on guard.
- X2: cases B-E, seeds 0-2: fine-tuning with 30, 100, 300 labels from the broken model, and from the Scalpel-repaired model with 300 labels.
