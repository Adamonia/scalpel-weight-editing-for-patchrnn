# Pilot 3 (exploratory): which verification filters out wrong weight edits?
Fixed before any result, 2026-12-24.
Models: 15 English-only models (word, subword, character; 5 seeds). Start state: a random half of the Spanish glossary is already written.
Candidates: 60 per model, 10 of each kind: correct batch (10 words), mixed (half wrong), wrong (shuffled), noise of matched norm,
shrink of 10 trained English rows (x 0.7), output-bias shift. The filter does not know the kind.
Outcome: accuracy on Spanish test + English test. All sentences are split at random in two halves: one half gives the TRUE effect, the other
half supplies guard and diag samples. Harmful: true effect <= -0.1 points. Useful: >= +0.1 points. Others are neutral.
Guard size 100, 200, 400 (half Spanish, half English); diag has the same size; 200 random draws.
Strategies: none; not-fall (Scalpel default: no fall on diag and on guard); rise (strict rise on both); mcnemar (guard, one-sided exact p < 0.05);
bonf (the same with alpha 0.05/60); eval (betting e-value on discordant pairs, accept at 20; simple PACE-like rule);
dose (rise, and half the edit does not fall and is not better than the full edit); placebo (rise, and better than a norm-matched permuted edit);
twin (rise, and rise on the next seed of the same model family with the same guard); all (rise + dose + placebo + twin).
Extra cost of a strategy = number of extra model evaluations. Edits are judged one at a time from the same start state (no compounding).
