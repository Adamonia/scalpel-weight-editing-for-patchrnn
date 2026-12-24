# Protocol 2: write first, then tune
Fixed on 2026-12-24, before any Spanish label was read and before any result of this experiment.

Question: does writing glossary meanings into the embedding weights BEFORE few-label fine-tuning help more than putting the same glossary on the input?
Base models: the 15 English-only models of protocol 1 (word, subword, character; 5 seeds), unchanged.
Languages: Spanish = main test. The Spanish test part was never read or scored before. The Spanish glossary was written from an unlabelled word list only;
no diag feedback was used. Polish = replication (its test part was already scored once, for other arms, in protocol 1; its glossary v1 saw diag errors).
Splits: as in protocol 1. diag = 3 labels per intent (training), guard = 2 per intent (choice of settings), holdout = test part without duplicates of train/valid.
Arms, all with full fine-tuning on the same diag labels:
 T0 from the original weights
 T1 from edited weights (compose_rows with the glossary only; no labels; word: ridge 1e-3, protect 5; subword and character: ridge 0.01, protect 5, anchor 30)
 T2 from the original weights, with the glossary as input dictionary in training and at test time
 T3 placebo: as T1, with the meanings shuffled over the words
Settings: (lr, epochs) from {(3e-4,30),(1e-3,10),(1e-3,30),(3e-3,10)}, chosen on guard with seed 0, separately for each arm, representation and language, at 3 labels
per intent. T3 uses the setting of T1. The settings then stay fixed for seeds 0-4 and for the 1-label condition (first diag label of each intent).
Primary metric: holdout macro F1, mean over 5 seeds, 3 labels per intent.
Primary test: T1 against T2 on Spanish, for each representation. Sign-flip permutation test over per-intent F1 differences, 100,000 flips, Holm over 3.
DECISION RULE: continue with "write first, then tune" only if T1 beats T2 significantly in at least 2 of 3 representations on Spanish. If not, drop the idea.
Secondary (reported): T1-T0, T1-T3, the same tests on Polish, the 1-label condition, English test F1.
