
Note (before the session u02): its tool server stopped at the memory limit during the start, no agent took part. It is started again later.
Session u05 (d3, repeat 1): stopped by the safeguards of the model provider (category "reasoning_extraction"), API error, no result. It is not repeated and the task text is not changed. Reported as stopped.
Addition on 2026-12-25 (after 11 started sessions, asked by the author): the share of sessions that the safeguards of the model provider stop is counted and reported. A stopped session is not repeated, the task text is not changed to avoid the filter, and no other model replaces the agent.
Sessions u04, u07, u11, u14: the diagnosis has 121 to 123 words (limit 120). No effect on the result.
Test before part C: the finetune command was tried in folder v12 by the coordinator (guard metrics only, holdout not read); its log and state were deleted. No agent took part.
Session u02 (d1, repeat 2): the tool server stopped at the memory limit during the final test. The edit was committed and the diagnosis was sent before. The final test is run from the saved state; nothing is changed (as session t09 of round 4).
SmolLM2 with 5 bits: the published repair (channel equalisation) gives 1.8 to 29.5 %. The entry rule holds.
From session w03 on, the tool confirms "finish" before the final test and uses one thread (w01, w02: two threads). No effect on the result. Reason: the final test of a language model takes minutes, and the call of the agent in w01 timed out.
Session w03: the tool server stopped at the memory limit during the final test (edit committed, diagnosis sent). The final test is run from the saved state.
Session w11 (SmolLM2): the agent had sent "finish" (edit committed, diagnosis saved) when its task was stopped from outside. The final test ran to its end in the tool server. The token count of this session was not reported.
Fine-tuning comparison for l1: before the first run, the rounding was put in the loop for the "output layer only" settings too (without it the gradient of a rounded output matrix is zero).
Extra comparison, declared after the plan and before its result: SmolLM2 and Qwen are fine-tuned in full (all layers) on a GPU, with the l1 recipe. The CPU recipe of the plan (last four layers) is kept.
Session w12 (healthy English encoder): checked after the session and outside the plan. The agent named eight output classes that "had no training examples". The training sample of this model (3,000 texts, random) contains exactly eight classes with no text, and they are the same eight classes. The authors had not checked this. The agent had only the weights and the diagnostic part. The key counts the model as healthy, so the grade stays "no". The edit changed the correct answers on these classes from 0 to 6 of 13 holdout texts and on the other classes from 1,573 to 1,570.
Session w15 (Qwen, 7 bits) ended normally. All 43 sessions of the plan are finished; 1 of 43 was stopped by the provider (u05).
Session u08 used the gradient of the output with respect to the input in one analysis script (not allowed; no training).
Extra check after the sessions (not planned): clipping of the range, which is used as published repair for RoBERTa and BETO, is also tried on SmolLM2 and Qwen (lmclip.py). The reference of the plan (equalisation) stays.
Qwen fine-tuning (last four layers): the first start ran out of memory; the script now copies only the trained layers.
