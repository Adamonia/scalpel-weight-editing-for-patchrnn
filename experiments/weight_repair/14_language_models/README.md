# 14. Language models (planned)
Pilot only. The plan is in `PLAN.md`; no agent session was started.
- `lmcheck.py` reads the RoBERTa-base weights from the official spaCy package `en_core_web_trf` 3.7.3 (457 MB, not in git).
- `lmpilot.py` runs the model on a CPU and rounds it: 76.6 % (not rounded), 64.2 % (6 bits), 15.2 % (5 bits).
- `finetuning_cost.py` measures the cost of the fine-tuning comparison: 0 to 11 minutes for all settings of one model, on 2 cores.
