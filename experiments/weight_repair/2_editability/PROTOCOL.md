# Protocol: does writing meaning into weights beat writing it into the input?
Fixed on 2026-12-21, before any Polish label was read by the experimenter for editing and before any test result.

Data: Leyzer 0.2.0 (fedcsis release), 193 intents. Models are trained on en-US train only.
Splits (Polish):
- word list: 600 most frequent Polish words of pl-PL train, text only, no labels.
- diag: 3 utterances per intent, drawn from pl-PL valid (seed 0). The editor may read text, labels and errors.
- guard: 2 utterances per intent, drawn from the rest of valid. Aggregate metrics only. Used to choose settings of ALL methods.
- holdout: pl-PL test, minus utterances that also occur in pl-PL train or valid. Read once, after every arm is frozen.
Representations: word (1 row), subword (pretrained WordLlama pieces), character (hashed 3-5-grams). Same Transformer encoder. 5 seeds.
Arms:
 A0 original | A1 placebo: v0 meanings shuffled over words, written to weights
 A2 input dictionary v0 | A3 weights written from v0 (no labels)
 A4 input dictionary v1 = v0 revised by the editor after reading diag errors
 A5 Scalpel: weights written from v1, plus weight-only adjustments that use diag
 A6 gradient fine-tuning on diag: (a) from the original model, (b) from the A3 weights
 A7 retraining on the released machine-translated Polish train set (all labels)
 A5d ablation: each row of A5 replaced by its nearest English word and used as a dictionary
The dictionary may translate every listed word. Weight edits must keep English valid macro F1 within 1.0 point.
Primary metric: macro F1 over intents on the holdout, mean over 5 seeds.
Primary test: A5 against A4, for each representation. Per-intent F1 differences (mean over seeds), two-sided sign-flip permutation
test (100,000 flips), Holm correction over the 3 representations. alpha = 0.05.
DECISION RULE: continue only if A5 beats A4 significantly in at least 2 of 3 representations.
Second condition for the claim "Scalpel is the better tool": A5 must not be significantly worse than A6 (best of a, b by guard).
Settings of the A5 recipe are chosen on diag+guard with seed 0 and then applied unchanged to seeds 1-4.

## Amendment 1 (before any holdout result)
Seen so far: diag, guard and English valid of the word model, seed 0.
- Added arm A6c, a stronger gradient baseline: start from weights written from v1, train ONLY the rows of Polish words on diag. English is protected by design.
- A6 (b) also uses v1 instead of v0, so that every label-using arm has the same glossary.
- The best A6 variant is chosen on guard with seed 0, separately for each representation, among those that keep English within 1 point ("A6 safe"), and among all ("A6 any").
- The second condition is tested against "A6 safe" and reported against "A6 any".
- A7 is run with 2 seeds, because of run time.

## Amendment 2 (before any holdout result)
Seen so far: diag, guard, English valid of word and subword models, seed 0.
- Added arm A6d: full fine-tuning on diag mixed with 3 x 533 random English training utterances (replay), from weights written from v1.
  Reason: the Scalpel recipe also uses English training data (intent mean vectors), so the gradient baseline may use it too.
- The Scalpel recipe edits only the embedding table. No output-layer edit is used, because the question is about the text representation.
- "Anchor" constraints (English words keep their vectors) are part of the subword and character recipes.

## Freeze (before any holdout result)
Chosen on diag + guard + English valid, seed 0. Applied unchanged to seeds 0-4.
- A5 recipes (compose_rows): word ridge 1, omega 100, protect 5, anchor 0 | subword ridge 0.03, omega 100, no protect, anchor 30 | char ridge 0.01, omega 100, protect 5, anchor 3
- A1, A3: ridge 1e-3, no labels, no protection (all representations)
- A6 safe: "rows", lr 0.01, 10 epochs. A6 any: word and char "full" lr 0.001, 10 epochs; subword "replay" lr 0.001, 10 epochs.
- A5d: every A5 word vector replaced by the nearest English word (cosine), used as an input dictionary on the original model.
- Sentence translation (extra, reported only): the editor LLM translates 200 random holdout utterances after everything else is frozen, without seeing labels.
- English cost is measured on English TEST.
