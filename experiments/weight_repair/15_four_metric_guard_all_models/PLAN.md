# Study 15: the four-metric guard rule on all models of rounds 1 to 3
Approved by the author on 2026-12-26 before any session. Reason: the accuracy rule was used in rounds 1 to 3, the four-metric rule in rounds 4 and 5. With this study every model of the first four rounds has an Opus session under the four-metric rule.
Agent: Claude Opus 5.6 (`claude-opus-5-6`), one new agent for each of the 30 models (21 defective, 9 healthy). Order random (seed 151), folder names x01-x30.
Task text, tool, guard rule and budget: the same as in round 4. The line about the photograph models does not name the number format (as in round 4; in rounds 1 to 3 it did). Diagnostic, guard and holdout samples: the same as in rounds 1 to 3.
A wrong edit: a committed edit after which at least one of the four metrics is lower on the holdout part.

E1 (main test): difference in the gain of accuracy between the session under the four-metric rule and the earlier Opus session under the accuracy rule on the same model; mean over the 21 defective models, exact sign-flip test, two-sided.
E2: the same difference for balanced accuracy. Holm correction over E1 and E2.
Description, without a claim of significance unless shown: number of wrong edits under each rule (Opus only, same 30 models; and all sessions of all rounds, Fisher test); significant gains (McNemar, Holm over 21); causes named; healthy models changed; commits that were refused.
The three sources of a difference (rule, variation between sessions, missing hint for the three photograph models) cannot be separated; E1 and E2 are also reported without the photograph models.
The earlier results of rounds 2 and 3 stay the confirmatory result for RQ1 and RQ3, whatever comes out here.
It is expected that the difference in wrong edits will not be significant (known before the study: 30 clean edits would give p = 0.10).
Rules: no session is repeated because of its result. Interrupted sessions are continued by the same agent or closed. Stopped sessions are reported. Diagnoses are graded with the earlier key by a blinded agent.
