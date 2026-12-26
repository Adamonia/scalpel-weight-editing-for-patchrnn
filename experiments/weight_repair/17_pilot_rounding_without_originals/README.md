# 17. Pilot: is rounding repairable if only the rounded weights exist?

Diagnostic part (300 samples) and guard part (300 samples) only; the holdout part was not read. No agent sessions.

- Photograph models, batch norm folded into the convolutions (as in studies 7 to 15), 6 bits: a shift of the output bias or a rescaling of the layers repairs almost nothing.
- Photograph models, batch norm kept as separate layers, 5 bits: 17 to 26 % after rounding. New batch-norm statistics from the 300 diagnostic images give 71 to 80 % (84 to 92 % without rounding). The original weights are not needed.
- Language models (5 and 7 bits): a shift of the output bias gives 9 to 61 %. Fine-tuning of RoBERTa on 300 labels gives 67.0 % (13.7 % before). No published weight edit without the original weights is known to us.

`results.txt` has all values.
