# Run log of study 21 (pilot, stopped early on 2026-12-27)

- Part 1 was stopped after two of the eight models. Accuracy on the holdout part in %, fine-tuning with 30 labels, three draws: sentiment model 93.5, 93.3, 92.3 (before 73.7; with 300 labels 95.1); prompt injections 90.8, 82.8, 85.0 (before 56.3; with 300 labels 97.8; Opus 78.6). These two gains alone (19.3 and 29.9 points) give a mean of 6.1 points over eight models if the other six models gain nothing. The limit in the plan was 5.6 points. The idea was thus dropped. The result is not complete: the other six models were not run.
- Part 2 was not possible. 16 Opus agents were started to write training samples, and 15 were stopped by the safeguards of the provider before they wrote a file (reason given for 13 of them: reasoning_extraction). They were not started again and the task was not changed. Nothing was trained on written samples.
- No result of this pilot is used in the article.
