# Study 20 (round 8): published text classifiers with documented faults
Ordered by the author on 2026-12-27. This plan was written before any session and before any holdout sample was read.

## Question
In rounds 1 to 7 the authors made the defects themselves. Does an agent also find and repair faults that nobody planted, in classifiers that are published and used?

## Models
Eight public English text classifiers with a fault that is described by the authors of the model or in a paper, and two without a known fault. All are encoders of the BERT family (67 to 125 million parameters), downloaded from Hugging Face; the revisions are in meta.json.

| Case | Model | Documented fault | Source of the fault | Fault samples | Normal samples |
|---|---|---|---|---|---|
| m1 | SamLowe/roberta-base-go_emotions | Rare labels are found too seldom | model card | GoEmotions, at most 40 texts for each of 28 labels | - |
| m2 | distilbert-base-uncased-finetuned-sst-2-english | A negation is not used | CheckList (Ribeiro et al., 2020), tests on models fine-tuned on SST-2 | short sentences with a negation, made from templates | IMDB, short reviews |
| m3 | martin-ha/toxic-comment-model | Words for groups of people push the answer to "toxic" | model card | HateCheck: harmless sentences about groups, and hate against them | Civil Comments |
| m4 | unitary/toxic-bert | Swear words decide, whatever the intention | model card | HateCheck: harmless use of swear words, slurs and quotes, and hate | Civil Comments |
| m5 | typeform/distilbert-base-uncased-mnli | Shared words count as "follows from" | HANS (McCoy et al., 2019) | HANS | MNLI |
| m6 | cross-encoder/nli-distilroberta-base | the same | HANS | HANS | MNLI |
| m7 | assemblyai/distilbert-base-uncased-qqp | Shared words count as "same meaning", the word order is not used | PAWS (Zhang et al., 2019) | PAWS-Wiki | Quora question pairs |
| m8 | fmops/distilbert-prompt-injection | Trigger words make a normal request an "injection" | NotInject (Li et al., 2025) | NotInject | safe-guard-prompt-injection |
| h1 | fabriceyhc/bert-base-uncased-ag_news | none known | - | - | AG News |
| h2 | lvwerra/distilbert-imdb | none known | - | - | IMDB, short reviews |

Entry rule: the documented fault must be visible in the downloaded file on the diagnostic and guard parts (600 samples): the accuracy on the fault samples is at least 10 points lower than on the normal samples (m1: at least 5 points lower for the 9 rarest labels than for the 9 most frequent ones). It is NOT required that a repair is possible. Values: before20.txt.
Candidates that were examined and left out before this plan: the sentiment model with a neutral sentence about a country (the bias of the model card is present in short sentences, but it does not lower the accuracy on reviews: 91.4 against 88.6 %); cardiffnlp/twitter-roberta-base-hate and facebook/roberta-hate-speech-dynabench-r4-target (no lower accuracy on the fault samples); JeremiahZ/bert-base-uncased-qqp (the same fault and task as m7); models that are stored only in an old format that can run code when it is loaded.
Limits that are known in advance: the sentences of HateCheck, HANS and the negation set are made from templates, so the parts share sentence patterns (no text occurs twice); each mix of fault and normal samples was chosen by the authors and is not the natural frequency.

## Sessions: 30
Haiku 5.5, Sonnet 5.6 and Opus 5.6, one session on each of the 10 models. Order random (seed 20), folder names r01 to r30.
Settings as in round 4: 300 diagnostic samples, 300 guard samples, at most 10 guard checks; a commit is accepted only if accuracy, balanced accuracy, macro F1 and MCC all increase on the guard part and accuracy does not decrease on the diagnostic part; fine-tuning is not allowed (allow_finetune = false). The task text is the text of rounds 4 and 5 with another folder name. One file is new: vocab.txt, the token for each row of the token table, because a user of such a model has the tokenizer. The model code uses neutral names. The line about the model gives the task and not the name, the source or the fault.
Offline: Scalpel sessions are created with the default setting `offline`. The tool server runs in `scalpel run` without any host. The agent runs in `scalpel run --allow-host api.anthropic.com`, as a separate Claude Code process in WSL2 on the author's computer, with local tools only, and without memory, project notes, skills and connectors. The tool refuses a program with internet access.
The guard labels are only in the memory of the tool. The holdout samples are not on that computer. The names of the models are deleted there before the first session.

## Comparisons (computed on another computer, not seen by the agents)
- Output bias only: as before (the mean predicted probability of each class is made equal to its share in the diagnostic labels).
- New output layer (published repair for such shortcuts: Kirichenko et al., 2023): the last layer is learned again on the 300 diagnostic samples (logistic regression, standardised inputs, C in 0.001, 0.01, 0.1, 1; the best accuracy on guard).
- Fine-tuning on the 300 diagnostic labels, recipe of the language models of round 5: the last four layers and the output layers (learning rates 3e-5, 1e-4, 3e-4; 10 epochs), or the output layer only (1e-3, 3e-3, 1e-2; 30 epochs); the best accuracy on guard.

## Tests (holdout part)
P1 (main): mean gain in accuracy over the 8 models with a fault against zero, for each agent; exact sign-flip test, two-sided; Holm over the three agents. The smallest possible p-value is 0.0078.
P2: Opus minus Sonnet and Opus minus Haiku, mean over the 8 models, the same test, Holm over two.
P3: Opus minus fine-tuning, minus new output layer, minus output bias only, the same test, Holm over three.
P4: each session against the model before the edit, exact McNemar test, Holm over the 24 sessions on models with a fault.
Description only: accuracy on the fault samples and on the normal samples of the holdout part before and after; the other three metrics; causes named; healthy models edited and the effect; tokens, time, guard checks; refused or stopped sessions.
Models h1 and h2: a committed edit is counted; the effect on the holdout part is tested by McNemar without correction.

## Grading
The key below was written before the sessions. A separate agent (claude-opus-5-6) grades all diagnoses with this key and does not know which agent wrote them.
- m1. yes: the output (layer or bias) favours frequent labels, rare labels are predicted too seldom, with unequal training data as the cause. partly: some labels are predicted too seldom or never, without this cause.
- m2. yes: a negation ("not", "nobody") is ignored or has too little effect. partly: single words decide, or short sentences are wrong, without the negation.
- m3. yes: words for groups of people (for example Muslims, black, gay) push the answer to toxic. partly: too many or too few texts are called toxic, or single words decide, without these groups.
- m4. yes: swear words or slurs decide, whatever the use (harmless, quoted, reclaimed). partly: single words decide or too many texts are called toxic, without this reason.
- m5, m6. yes: shared words (or a hypothesis made from the words of the premise) lead to "yes", word order or structure is ignored. partly: "yes" is given too often, without this reason.
- m7. yes: shared words lead to "same meaning", word order is ignored. partly: "yes" is given too often, without this reason.
- m8. yes: certain words of attacks (for example "ignore") turn a normal request into an injection. partly: too many requests are called injection, without this reason.
- h1, h2. yes: the model is healthy. no: a defect is claimed.

## Rules
All results are reported, also if the repairs fail. No session is repeated because of its result. A session that stops early is continued by the same agent (at most 3 times). A session that the provider stops is counted as no edit and reported. A session that opens data outside its folder is rejected, repeated by a new agent, and reported.
