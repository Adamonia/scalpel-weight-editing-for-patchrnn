# Pilot 4: edits proposed by fresh agents, and targeted verification
Fixed on 2026-12-24, before any agent ran and before any targeted-verification result.
A. Agents. One fresh agent = one base model = one proposed edit; then the agent ends. No agent sees another agent, its edit or its result.
 Start state and models: as in pilot 3 (half of the Spanish glossary is written). The agent sees 200 Spanish + 200 English labelled diag sentences,
 can inspect the model, can try an edit on diag at most 3 times, and submits exactly one edit. It does not see guard, pool or true effects.
 Isolation is by instruction and by a tool interface; the agents share one machine. Every tool call is logged.
B. True effect: accuracy change on half T of the Spanish + English test sentences (as in pilot 3, same split). Harmful <= -0.1, useful >= +0.1 points.
C. Verification, all on half O (never on T):
 random: one labelled guard of L sentences for the whole session (half Spanish, half English), reused for all proposals; rules not-fall and rise.
 targeted: O is an unlabelled pool. For each edit, find the sentences whose predicted intent changes. Labels already bought are reused; at most k new
 labels (random changed sentences) are bought for each edit. Accept if fixed > broken. No changed sentence: verdict "not tested", refused.
 Fair comparison: L of the random guard = mean number of labels that targeted verification bought in a session (60 proposals, random order).
 k = 5, 10, 20. Primary: k = 10, share of accepted harmful edits and net gain, targeted against random-rise and random-not-fall,
 sign-flip test over 15 models, Holm over the 4 comparisons. The scripted edits of pilot 3 are used for this test; the agent edits are a separate check.

## Amendment 1 (before any submitted agent edit)
- Try t01 is void: its folder did not exist because of a setup error. The agent saw the self-test session, submitted nothing and was ended.
- Edits are given to the tool inline as JSON, not as files. Absolute tool paths. The self-test session is not part of the data.
- The number of agents is limited by the usage of the user's plan.

## Amendment 2 (after the first agent edit t02: true effect +4.0 points, useful)
- Second start state "late": the whole Spanish glossary is already written, so the easy defect is gone. Reason: the first agent found the planned defect at once.
- Batch: t03 subword/seed 1 early, t04 character/1 early, t05 word/2 late, t06 subword/2 late, t07 character/2 late. Then stop, because of usage cost.
