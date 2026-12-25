# 14. Repeats, free choice and language models

43 sessions of Opus 5.6 in three parts, with the four-metric guard rule. The plan (`PLAN.md`) was fixed before each part; all deviations are in `RUNLOG.md`.

| Part | Question | Result |
|---|---|---|
| B (13 + 1 sessions) | Is the result repeatable? | 13 of 13 finished repeats improve the model (Holm p < 0.001). Standard deviation of the gain: 3.1 points. |
| C (14) | What does the agent choose if fine-tuning is allowed? | Mean 80.0 %, fine-tuning alone 77.5 %, toolbox 75.5 %. Planned test against fine-tuning: +2.5 points, Holm p = 0.076, **not significant**. |
| A (15) | Does it work on language models with 110 to 494 million weights? | 12 defective models: 45.6 to 70.6 % (p < 0.001). Rounded models: far better than fine-tuning. Unbalanced data and later classes: the output bias and fine-tuning are better. |

One of 43 sessions (u05) was stopped by a safety filter of the provider. It was not repeated and the text was not changed.

Two observations outside the plan:
- Qwen2.5 with 7 bits: 194 changed weights bring the accuracy from 35.8 to 76.1 %. No published repair that was tried helps this model.
- One "healthy" model was not healthy: the agent named eight classes without a training example. The training sample confirms exactly these eight.

## Files
- `ana14.py`, `results14.txt`: all tests. `tab14.py`: tables of the article. `cost14.py`, `cost14.json`, `agent_costs.csv`, `meter.json`: tokens, time, processor time, memory.
- `blind14.py`: which model each session got. `serve14.py`: the tool of the agent. `build14*.py`: session folders. `rounds14.py`, `ref14c.py`: models and other methods of parts B and C.
- `lm*.py`: language models (`lmtrain.py` training, `lmcase.py` cases, `lmref.py` published repairs and output bias, `lmft.py` fine-tuning, `lmclip.py` extra check). Results in `reference/`.
- `runs/`: scripts, diagnosis, tool log and result of each session. `grades.json`, `grading_key.md`, `grade_key14.json`: blinded grades.
- `gpu/`: longer fine-tuning of the five rounded models on a graphics card (not in the plan, declared in `RUNLOG.md` before the results). `gpu_ft.py`: SmolLM2 and Qwen2.5. `gpu_enc.py` with `pack_enc.py`: RoBERTa and BETO. `gpu14.py`, `gpu14.txt`: tests against the agent. `lmlong.py`: the same search on the processor (stopped, too slow).

The longer search makes fine-tuning stronger (SmolLM2: 26.5 to 51.4 %), and the article uses these values. The agent stays significantly better for all five rounded models (SmolLM2: 71.0 %).
- `lmcheck.py`, `lmpilot.py`, `finetuning_cost.py`: pilot.

The weights are not in git (public models: RoBERTa-base, BETO, SmolLM2-360M, Qwen2.5-0.5B). The paths in the scripts are those of the study machine.
