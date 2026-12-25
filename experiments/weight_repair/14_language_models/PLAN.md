# Study 14: language models, repeated sessions, and a free choice of the repair
Status: PROPOSED. No session was started. The plan is frozen (SHA-256) before the first session.
Agents: Claude only. All work runs on 2 processor cores, without a GPU.

## Pilot (done, not a result)
RoBERTa-base (125 million parameters, official spaCy package, MIT) with a linear layer for 193 voice commands, 900 texts.
Not rounded 76.6 %; 8 bits 75.3 %; 6 bits 64.2 %; 5 bits 15.2 %; 4 bits 0.7 %. One scale for each tensor.
300 texts need about 4 to 18 seconds.

## Part A: language models (15 Opus sessions)
Four defects, three models each, and three healthy models:
rounding to 5 bits; unbalanced training data; classes that are learned later; average of separately trained networks.
A defect enters only if (1) it arises from normal training or use, (2) the accuracy falls by 5 points or more, (3) its published repair gives a significant gain.
A defect that fails is replaced before any session and is reported.
Main test: gain of Opus, sign-flip over the 12 defective models, two-sided.

## Part B: repeated sessions (14 Opus sessions)
The seven models of round 2 are examined two more times by new agents: three sessions for each model.
Reported: spread of the gain within one model, and how often the cause is named again. No test for significance.

## Part C: diagnosis, then a free choice (14 Opus sessions)
New models, two for each of the seven defects. The agent can edit weights, or request one fixed fine-tuning recipe, or do both. The guard rule with four metrics decides.
The agent gets no advice on when to choose which one.
Main test: agent with free choice against fine-tuning alone, sign-flip over 14 models, two-sided.
Second test: the same without D1. Holm correction over the two tests.
If the free choice is not better, this is reported.

## Rules for all parts
Same data parts (300 / 300 / holdout), neutral folder names, at most 10 guard checks, holdout read once.
No session is repeated because of its result. Interrupted sessions are continued by the same agent.

## Cost
43 sessions x about 100,000 tokens = about 4.3 million tokens. Rounds 1 to 4 used 120 sessions.
Smaller choice: Parts A and C only, 29 sessions, about 2.9 million tokens.
