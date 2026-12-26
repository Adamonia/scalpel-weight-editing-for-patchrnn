# Study 16: Sonnet and Haiku on the language models
Approved by the author on 2026-12-26 before any session. Reason: in part A of study 14 (round 5) only Opus examined the 15 language models.
Agents: Claude Sonnet 5.6 (`claude-sonnet-5-6`) and Claude Haiku 5.5 (`claude-haiku-5-5`), one new agent for each model, 30 sessions. The exact model ID is reported by each agent.
Models, samples (300 diagnostic, 300 guard, sealed holdout), task text, tool, guard rule (all four metrics must increase) and budget (10 guard checks): the same as for Opus in part A. Order random (seed 161), folder names y01-y30.
Main group: the same 12 defective models. Outside the group, description only: Qwen2.5-0.5B with 7 bits; healthy RoBERTa and BETO.

The Opus results are known when this plan is written. The Sonnet and Haiku results are not.
F1: mean gain in accuracy of Sonnet and of Haiku against zero, 12 models, exact sign-flip test, two-sided, Holm correction over the two tests.
F2: difference in accuracy, Opus minus Sonnet and Opus minus Haiku, same models and test, Holm correction over the two tests.
Description: each model (McNemar against the accuracy before the edit, Holm over the 12 models of each agent); causes named (exact McNemar against Opus, 12 models); healthy models changed; edits that lower a metric on the holdout part; sessions stopped by the provider; tokens, calls, time.
Rules: no session is repeated because of its result. Interrupted sessions are continued by the same agent or closed. A session that the provider stops is reported and is counted as no edit in the tests. Diagnoses are graded with the earlier key by an agent that does not know which agent wrote them.
At most two sessions run at the same time, because of the memory; SmolLM2 and Qwen2.5 run alone if possible.
