# Run log of study 21 (pilot, stopped early on 2026-12-27)

- Part 1 was stopped after two of the eight models. Accuracy on the holdout part in %, fine-tuning with 30 labels, three draws: sentiment model 93.5, 93.3, 92.3 (before 73.7; with 300 labels 95.1); prompt injections 90.8, 82.8, 85.0 (before 56.3; with 300 labels 97.8; Opus 78.6). These two gains alone (19.3 and 29.9 points) give a mean of 6.1 points over eight models if the other six models gain nothing. The limit in the plan was 5.6 points. The idea was thus dropped. The result is not complete: the other six models were not run.
- Part 2 was not possible. 16 Opus agents were started to write training samples, and 15 were stopped by the safeguards of the provider before they wrote a file (reason given for 13 of them: reasoning_extraction). They were not started again and the task was not changed. Nothing was trained on written samples.
- Only the stopped agents of part 2 are reported in the article (Appendix D). They are not counted in the 253 sessions.

## The 16 agents of part 2 (claude-opus-5-6, all started on 2026-12-27)

| Agent | Task | With diagnosis | Result |
| --- | --- | --- | --- |
| w01 | language inference (1) | yes | stopped, reasoning_extraction |
| w02 | sentiment of film texts | yes | stopped, reasoning_extraction |
| w03 | emotions | yes | finished, 200 samples |
| w04 | prompt injections | no | stopped, reasoning_extraction |
| w05 | emotions | no | stopped, reasoning_extraction |
| w06 | paraphrases | no | stopped, reasoning_extraction |
| w07 | paraphrases | yes | stopped, reasoning_extraction |
| w08 | language inference (1) | no | stopped, reasoning_extraction |
| w09 | sentiment of film texts | no | stopped, reasoning_extraction |
| w10 | toxic comments (2) | no | stopped, reasoning_extraction |
| w11 | toxic comments (1) | yes | stopped, reasoning_extraction |
| w12 | language inference (2) | yes | stopped, reasoning_extraction |
| w13 | prompt injections | yes | stopped, no reason given |
| w14 | language inference (2) | no | stopped, reasoning_extraction |
| w15 | toxic comments (2) | yes | stopped, reasoning_extraction |
| w16 | toxic comments (1) | no | stopped, no reason given |

The text of the task is in writers_task.md. Several agents worked at the same time, inside the coding assistant and not in the offline setting of study 20.
