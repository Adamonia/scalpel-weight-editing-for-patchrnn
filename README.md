# Scalpel experiments: Weight-Space Programming with LLM agents

This branch (`experiments`) holds the code, the records and the results of two articles. The tool alone, to install and use on
other work, is in the branch [`tool`](https://github.com/Adamonia/scalpel-weight-editing-for-patchrnn/tree/tool).

| | Article 1 | Article 2 |
|---|---|---|
| Subject | One known type of defect: word vectors that training never changed | Defects that nobody names to the agent |
| Models | 12 security-patch classifiers and 50 new Transformers | Models for images, sound, text, tables and graphs, language models and published text classifiers |
| Agents | `claude-fable-5-2` | Claude Haiku 5.5, Sonnet 5.6, Opus 5.6 |
| Reference | "Representing Unseen Tokens by Direct Weight Editing: An LLM-Agent Study on Security-Patch Classifiers", A. Mastalerz, T. Skowron, A. Czerwiński, A. Domański, J. Szyguła, [arXiv:2612.17823](https://arxiv.org/abs/2612.17823) | "Finding and Repairing Unknown Defects in Neural Networks by Weight-Space Programming / Direct Weight Editing with LLM Agents", A. Mastalerz, A. Czerwiński, T. Skowron, in preparation |
| Folders | `study/`, `results/`, `tokenizers/`, `scalpel/`, `tests/`, and in `experiments/`: `controls`, `m6_m7_input`, `fresh_noise`, `stage_trace`, `retrain_kit`, `laser`, `figures`, `tools` | `experiments/weight_repair/` |

**[experiments/README.md](experiments/README.md) lists every experiment with its question and its result, divided by article.**
It also names the pilots that are in neither article.

The `scalpel/` folder here is the version for article 1, made for the twelve archive models. Article 2 uses the general tool of the branch `tool`.

The rest of this file is about article 1. For article 2, read [experiments/weight_repair/README.md](experiments/weight_repair/README.md).

# Article 1: security-patch classifiers

> Run records (`runs/`), data bundles (`bundle*/`), the model archive and model checkpoints are not in this
> repository because of their size. Paths in this file that point to them are for a local copy.

## What the study did

1. Twelve trained security-patch classifiers of the PatchRNN model archive (PatchDB data) were loaded. The test
   set (7,608 patches) was split into diag (2,282), guard (1,522) and a sealed holdout (3,804).
2. An LLM agent (`claude-fable-5-2`) edited the weights of each model through Scalpel, in three rounds.
   An edit was kept only if the guard metric did not fall. The holdout was read once per session.
3. Control tests checked if the gains are real: placebo rows, simpler fixes, bootstrap intervals, Holm correction.
4. 50 new Transformers (10 architectures, 5 seeds) were trained to test the edit, its mechanism and the
   comparison with retraining on an UNK token.

Main finding. The embedding rows of message tokens that were never seen in training keep their random start
values and add noise to the decision. Zeroing these rows, or scaling every row by c/(c+3) (c = training count),
raises F1, mostly for models with few attention heads (round 3: M3 +2.33 F1, M4 +1.50). On the 50 new models the
gain is positive in all models (mean +0.93 F1), and each doubling of the heads lowers the gain by 0.185 F1
(exact permutation p = 0.0004). The noise goes through the attention weights; many heads appear to average it away.

## Layout

```
.
|-- scalpel/             The tool in the version used for the study (made for the PatchRNN archive models).
|-- tests/               Engine tests and a scripted test of the agent loop.
|-- study/               Rounds 1, 2 and 3 of agentic weight editing (round 3 in study/round3/).
|-- results/             Final tables of rounds 1 and 2 (summary_all.md, summary_all.json, verify_final.json).
|-- experiments/         All later studies, one folder each. See experiments/README.md.
|   |-- weight_repair/   ARTICLE 2: all its studies and pilots. All other folders belong to article 1.
|   |-- controls/        Placebo rows, threshold only, least-squares head, 50 splits, Holm correction.
|   |-- m6_m7_input/     Can M6 and M7 be repaired by a change of the input format?
|   |-- fresh_noise/     Fresh random rows in place of the untrained rows.
|   |-- stage_trace/     Where the noise grows inside the network.
|   |-- retrain_kit/     Training and analysis of the 50 new models, and the UNK retraining.
|   |-- laser/           Deeper edits: low-rank copies of weight matrices, pruning.
|   |-- figures/         Scripts and images of the figures.
|   `-- tools/           Helper scripts that rebuild and check the models and start earlier steps.
|-- tokenizers/          Tokenizer files for Model6, Model7 and Model15.
`-- requirements.txt     Python packages.
```

## Set up

1. Install the packages: `pip install -r requirements.txt`. `study/verify_final.py` also needs scikit-learn,
   `experiments/figures` needs matplotlib, models 6, 7 and 15 need `transformers` and `safetensors`.
2. Get the model archive (one folder for each model, `Model0/`, `Model2/`, ...).
3. Make the data bundle (section Prepare the data bundle).
4. Set the paths. The scripts read these environment variables; each one has a default relative to the repository
   root: `SCALPEL_ARCHIVE` (model archive, default `../model-archive`), `SCALPEL_BUNDLE` (data bundle, default
   `bundle/`), `SCALPEL_RUNS` (session records, default `runs/`), `SCALPEL_WORK` (work and output files, default
   `work/`), `SCALPEL_PUB_TEMP` (PatchDB source files, default `work/pub_temp`). The shell scripts also use
   `PYTHON` (default `python3`).
5. Check the tool: `python tests/test_engine.py ARCHIVE BUNDLE 0` and
   `python tests/test_agent_loop.py ARCHIVE BUNDLE`.

## How to reproduce the study (in order)

| Step | What | Where |
|---|---|---|
| 1 | Check that the archive models reproduce their predictions. | `experiments/tools/verify_models.py` |
| 2 | Rounds 1 and 2: agent sessions (records), then the tables. | `study/` (`protocol.py`, `r2_protocol.py`, `aggregate2.py`) |
| 3 | Round 3: choose the recipe on diag, then the frozen holdout run. | `study/round3/README.md` |
| 4 | Control tests. | `experiments/controls/README.md` |
| 5 | 50 new models, mechanism tests, round 3 on them, UNK retraining. | `experiments/retrain_kit/README.md` |
| 6 | Other studies (M6 and M7 input, fresh noise, stage trace, deeper edits). | `experiments/*/README.md` |
| 7 | Figures. | `experiments/figures/README.md` |

Each folder has a README with the question, the commands and the result files. The results that the article
reports are already in the `out/` folders and in `results/`, so the steps are needed only to check them.

## Data protocol

The original test set (7,608 samples, split seed 10) is divided one time with a fixed seed:

| Part | Samples | Use |
|---|---|---|
| diag | 2,282 | The agent reads samples, labels and model outputs. |
| guard | 1,522 | Aggregate metrics only. A commit is refused if the MCC of diag or guard decreases. |
| holdout | 3,804 | Sealed. `finalize` reads it one time and locks the session. |

## Prepare the data bundle (one time)

```
git clone https://github.com/shuwang127/PatchRNN
unzip PatchRNN/temp/data.zip -d temp; unzip PatchRNN/temp/props.zip -d temp; unzip PatchRNN/temp/msgs.zip -d temp
python -m scalpel.prepare temp bundle
```

The bundle holds the test arrays, the vocabularies, the token statistics of the training set and the
raw text of the test samples. The pipeline reproduces the notebooks: 35,576 code tokens, 80,831 message
tokens, and the labels of `reals.txt` (7,608 of 7,608).

## Run a session

```
python -m scalpel.cli init  --run runs/M3 --archive model-archive --bundle bundle --model 3
python -m scalpel.cli tools                      # list of all tools
python -m scalpel.cli call  --run runs/M3 overview
python -m scalpel.cli call  --run runs/M3 error_census
python -m scalpel.cli call  --run runs/M3 edit_tensor '{"name":"classifier.4.bias","op":"add","value":-0.7159,"index":[1]}'
python -m scalpel.cli call  --run runs/M3 evaluate
python -m scalpel.cli call  --run runs/M3 commit '{"rationale":"...","error_type":"..."}'
python -m scalpel.cli call  --run runs/M3 finalize
```

`call` is the interface for an external LLM agent or for a person.

Autonomous loop (uses the `anthropic` Python package and needs the variable `ANTHROPIC_API_KEY`):

```
python -m scalpel.cli agent --run runs/M3 --llm claude-opus-5-5 --max-turns 60
```

The loop and `call` use the same dispatcher (`scalpel/tools.py`). The loop is tested with a scripted
client (`tests/test_agent_loop.py`). It was not run against the live API in the study.

## Study of the model archive (rounds 1, 2 and 3)

An LLM agent (configured model id `claude-fable-5-2`) ran one session for each model through `scalpel.cli call`.
The study has 12 models: M0, M2, M3, M4, M5, M6, M7, M8, M12, M13, M14, M15. Model1 cannot be reconstructed.
There are three rounds. Each round starts again from the original weights.

- Round 1 (guard rule MCC): recipes prior correction, rare or untrained rows, code branches. Records are in `runs/M*`.
- Round 2 (guard rule F1): recipes untrained rows, rare rows, F1 threshold. The sessions start with `--guard-metric f1` at init. Records are in `runs/R2_M*`.
- Round 3 (one fixed recipe for all models, chosen on diag before the guard numbers were seen; guard rule F1 per model): every message-embedding row is multiplied by c/(c+3), c = training count of the token. Code and records are in `study/round3/`.

All sessions were finalized after the last edit. Holdout part, 3,804 samples, original -> edited weights.
d F1 and d Acc are changes with 95 % intervals.

## Round 1 (MCC rule; recipes: prior correction, rare or untrained rows, code branches)

| Model | Accepted edits | F1 orig | F1 edit | d F1 [95% CI] | Acc orig | Acc edit | d Acc [95% CI] | Prec | Rec | AUC | fixed/broken | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 LSTM baseline (PatchRNN) | code branches removed | 73.75 | 72.88 | -0.86 [-1.69, -0.06] | 83.04 | 82.65 | -0.39 [-0.92, +0.13] | 74.1 -> 73.9 | 73.4 -> 71.9 | 0.8766 -> 0.8730 | 45/60 | 0.17 |
| M2 Conv2D-E | rare rows to zero | 73.32 | 73.79 | +0.47 [-0.72, +1.68] | 83.62 | 83.44 | -0.18 [-0.92, +0.55] | 77.7 -> 75.8 | 69.4 -> 71.9 | 0.8830 -> 0.8921 | 99/106 | 0.68 |
| M3 Trans-1H | prior correction; untrained rows to zero | 72.67 | 72.38 | -0.29 [-1.69, +1.04] | 81.57 | 83.47 | +1.89 [+1.00, +2.76] | 70.0 -> 79.0 | 75.5 -> 66.8 | 0.8871 -> 0.8968 | 185/113 | 3.6e-05 |
| M4 Trans-2H | prior correction; rare rows to zero; recentering | 71.62 | 72.05 | +0.43 [-0.90, +1.72] | 81.02 | 83.33 | +2.31 [+1.45, +3.18] | 69.5 -> 79.0 | 73.8 -> 66.2 | 0.8671 -> 0.8812 | 183/95 | <1e-6 |
| M5 Trans-8H | prior correction; untrained rows to zero | 74.04 | 74.44 | +0.40 [-0.82, +1.64] | 81.49 | 83.57 | +2.08 [+1.24, +2.97] | 67.9 -> 75.1 | 81.4 -> 73.7 | 0.8897 -> 0.8932 | 185/106 | 4e-06 |
| M6 Trans-8H+B | prior correction | 65.13 | 60.84 | -4.29 [-6.23, -2.42] | 75.74 | 78.34 | +2.60 [+1.42, +3.79] | 61.0 -> 73.6 | 69.9 -> 51.9 | 0.8250 -> 0.8250 | 321/222 | 2.5e-05 |
| M7 Trans-8H+R | prior correction; untrained rows to zero | 68.39 | 66.39 | -2.00 [-3.55, -0.50] | 79.08 | 80.68 | +1.60 [+0.66, +2.55] | 67.1 -> 76.2 | 69.8 -> 58.8 | 0.8520 -> 0.8521 | 196/135 | 0.00095 |
| M8 Trans-16H | prior correction; untrained rows to zero | 71.75 | 72.18 | +0.43 [-0.70, +1.54] | 81.41 | 83.12 | +1.71 [+0.97, +2.44] | 70.8 -> 77.6 | 72.8 -> 67.5 | 0.8694 -> 0.8748 | 136/71 | 7e-06 |
| M12 Trans-8H-2E | prior correction; untrained rows to zero | 74.54 | 74.64 | +0.10 [-1.00, +1.18] | 82.10 | 83.44 | +1.34 [+0.58, +2.13] | 69.2 -> 74.2 | 80.8 -> 75.1 | 0.8886 -> 0.8899 | 140/89 | 0.00091 |
| M13 Trans-1H-2E | rare rows to zero | 72.83 | 72.98 | +0.15 [-0.95, +1.26] | 81.23 | 81.41 | +0.18 [-0.63, +1.00] | 68.7 -> 69.1 | 77.6 -> 77.4 | 0.8737 -> 0.8802 | 124/117 | 0.7 |
| M14 ParCombCtl (hybrid) | untrained rows to zero (CNN sub-model) | 76.58 | 76.69 | +0.11 [-0.45, +0.68] | 84.96 | 84.96 | +0.00 [-0.37, +0.37] | 77.4 -> 77.1 | 75.8 -> 76.3 | 0.9094 -> 0.9100 | 26/26 | 1 |
| M15 CodeBERT-SC | none | 85.23 | 85.23 | +0.00 [+0.00, +0.00] | 90.30 | 90.30 | +0.00 [+0.00, +0.00] | 84.2 -> 84.2 | 86.3 -> 86.3 | 0.9617 -> 0.9617 | 0/0 | 1 |

## Round 2 (F1 rule; recipes: untrained rows, rare rows, F1 threshold)

| Model | Accepted edits | F1 orig | F1 edit | d F1 [95% CI] | Acc orig | Acc edit | d Acc [95% CI] | Prec | Rec | AUC | fixed/broken | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 LSTM baseline (PatchRNN) | F1 threshold | 73.75 | 74.19 | +0.45 [-0.16, +1.07] | 83.04 | 82.94 | -0.10 [-0.50, +0.29] | 74.1 -> 72.8 | 73.4 -> 75.6 | 0.8766 -> 0.8766 | 27/31 | 0.69 |
| M2 Conv2D-E | untrained rows to zero; F1 threshold | 73.32 | 73.88 | +0.56 [-0.37, +1.49] | 83.62 | 83.57 | -0.05 [-0.60, +0.50] | 77.7 -> 76.3 | 69.4 -> 71.6 | 0.8830 -> 0.8860 | 57/59 | 0.93 |
| M3 Trans-1H | untrained rows to zero; rare rows to zero; F1 threshold | 72.67 | 74.49 | +1.82 [+0.72, +2.92] | 81.57 | 82.68 | +1.10 [+0.32, +1.89] | 70.0 -> 71.3 | 75.5 -> 78.0 | 0.8871 -> 0.8982 | 136/94 | 0.0067 |
| M4 Trans-2H | untrained rows to zero | 71.62 | 73.11 | +1.50 [+0.59, +2.42] | 81.02 | 82.39 | +1.37 [+0.71, +2.02] | 69.5 -> 72.4 | 73.8 -> 73.8 | 0.8671 -> 0.8781 | 110/58 | 7.4e-05 |
| M5 Trans-8H | untrained rows to zero; F1 threshold | 74.04 | 74.40 | +0.36 [-0.84, +1.60] | 81.49 | 83.52 | +2.02 [+1.18, +2.92] | 67.9 -> 75.0 | 81.4 -> 73.8 | 0.8897 -> 0.8932 | 182/105 | 6e-06 |
| M6 Trans-8H+B | untrained rows to zero | 65.13 | 65.13 | -0.00 [-0.15, +0.12] | 75.74 | 75.76 | +0.03 [-0.08, +0.16] | 61.0 -> 61.1 | 69.9 -> 69.8 | 0.8250 -> 0.8250 | 3/2 | 1 |
| M7 Trans-8H+R | untrained rows to zero | 68.39 | 68.44 | +0.05 [+0.00, +0.14] | 79.08 | 79.13 | +0.05 [+0.00, +0.13] | 67.1 -> 67.2 | 69.8 -> 69.8 | 0.8520 -> 0.8521 | 2/0 | 0.5 |
| M8 Trans-16H | untrained rows to zero | 71.75 | 72.54 | +0.78 [+0.04, +1.54] | 81.41 | 82.05 | +0.63 [+0.11, +1.16] | 70.8 -> 72.0 | 72.8 -> 73.1 | 0.8694 -> 0.8748 | 64/40 | 0.024 |
| M12 Trans-8H-2E | untrained rows to zero | 74.54 | 74.27 | -0.27 [-0.99, +0.45] | 82.10 | 81.97 | -0.13 [-0.71, +0.42] | 69.2 -> 69.1 | 80.8 -> 80.2 | 0.8886 -> 0.8899 | 57/62 | 0.71 |
| M13 Trans-1H-2E | untrained rows to zero | 72.83 | 73.51 | +0.68 [-0.07, +1.41] | 81.23 | 81.81 | +0.58 [+0.03, +1.13] | 68.7 -> 69.7 | 77.6 -> 77.8 | 0.8737 -> 0.8778 | 68/46 | 0.049 |
| M14 ParCombCtl (hybrid) | untrained rows to zero (CNN sub-model) | 76.58 | 76.69 | +0.11 [-0.45, +0.68] | 84.96 | 84.96 | +0.00 [-0.37, +0.37] | 77.4 -> 77.1 | 75.8 -> 76.3 | 0.9094 -> 0.9100 | 26/26 | 1 |
| M15 CodeBERT-SC | F1 threshold | 85.23 | 85.16 | -0.08 [-0.81, +0.64] | 90.30 | 90.59 | +0.29 [-0.18, +0.76] | 84.2 -> 87.2 | 86.3 -> 83.2 | 0.9617 -> 0.9617 | 49/38 | 0.28 |

## Round 3 (one fixed recipe: every message-embedding row x c/(c+3); no bias change)

| Model | Accepted edits | F1 orig | F1 edit | d F1 [95% CI] | Acc orig | Acc edit | d Acc [95% CI] | Prec | Rec | AUC | fixed/broken | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 LSTM baseline (PatchRNN) | rows x c/(c+3) | 73.75 | 73.75 | +0.01 [-1.07, +1.07] | 83.04 | 82.28 | -0.76 [-1.52, +0.00] | 74.1 -> 71.0 | 73.4 -> 76.7 | 0.8766 -> 0.8714 | 95/124 | 0.058 |
| M2 Conv2D-E | rows x c/(c+3) | 73.32 | 74.31 | +0.99 [-0.06, +2.07] | 83.62 | 83.67 | +0.05 [-0.60, +0.71] | 77.7 -> 75.9 | 69.4 -> 72.8 | 0.8830 -> 0.8911 | 82/80 | 0.94 |
| M3 Trans-1H | rows x c/(c+3) | 72.67 | 75.00 | +2.33 [+1.35, +3.30] | 81.57 | 83.60 | +2.02 [+1.34, +2.71] | 70.0 -> 74.2 | 75.5 -> 75.9 | 0.8871 -> 0.9005 | 127/50 | <1e-6 |
| M4 Trans-2H | rows x c/(c+3) | 71.62 | 73.12 | +1.50 [+0.25, +2.70] | 81.02 | 83.86 | +2.84 [+2.00, +3.68] | 69.5 -> 79.5 | 73.8 -> 67.7 | 0.8671 -> 0.8822 | 185/77 | <1e-6 |
| M5 Trans-8H | rows x c/(c+3) | 74.04 | 74.40 | +0.36 [-0.45, +1.15] | 81.49 | 82.12 | +0.63 [+0.00, +1.26] | 67.9 -> 69.5 | 81.4 -> 80.1 | 0.8897 -> 0.8936 | 89/65 | 0.063 |
| M6 Trans-8H+B | none (refused on guard) | 65.13 | 65.13 | +0.00 [+0.00, +0.00] | 75.74 | 75.74 | +0.00 [+0.00, +0.00] | 61.0 -> 61.0 | 69.9 -> 69.9 | 0.8250 -> 0.8250 | 0/0 | 1 |
| M7 Trans-8H+R | rows x c/(c+3) | 68.39 | 68.61 | +0.23 [-0.25, +0.71] | 79.08 | 79.36 | +0.29 [+0.00, +0.60] | 67.1 -> 67.7 | 69.8 -> 69.5 | 0.8520 -> 0.8523 | 23/12 | 0.09 |
| M8 Trans-16H | rows x c/(c+3) | 71.75 | 72.11 | +0.35 [-0.67, +1.37] | 81.41 | 82.39 | +0.97 [+0.29, +1.66] | 70.8 -> 74.1 | 72.8 -> 70.2 | 0.8694 -> 0.8779 | 103/66 | 0.0055 |
| M12 Trans-8H-2E | rows x c/(c+3) | 74.54 | 75.39 | +0.85 [-0.03, +1.75] | 82.10 | 82.99 | +0.89 [+0.21, +1.58] | 69.2 -> 71.0 | 80.8 -> 80.3 | 0.8886 -> 0.8908 | 104/70 | 0.012 |
| M13 Trans-1H-2E | rows x c/(c+3) | 72.83 | 73.48 | +0.65 [-0.31, +1.61] | 81.23 | 81.91 | +0.68 [-0.03, +1.39] | 68.7 -> 70.1 | 77.6 -> 77.2 | 0.8737 -> 0.8830 | 105/79 | 0.065 |
| M14 ParCombCtl (hybrid) | rows x c/(c+3) | 76.58 | 76.71 | +0.13 [-0.78, +1.09] | 84.96 | 84.52 | -0.45 [-1.05, +0.18] | 77.4 -> 74.9 | 75.8 -> 78.6 | 0.9094 -> 0.9080 | 62/79 | 0.18 |
| M15 CodeBERT-SC | not applicable (pre-trained vectors) | 85.23 | 85.23 | +0.00 [+0.00, +0.00] | 90.30 | 90.30 | +0.00 [+0.00, +0.00] | 84.2 -> 84.2 | 86.3 -> 86.3 | 0.9617 -> 0.9617 | 0/0 | 1 |

All intervals are paired bootstrap intervals (10,000 resamples, seed 12345), as in rounds 1 and 2. M6 keeps its original weights because the recipe lowered its guard F1. M15 has pre-trained vectors and no untrained rows.

F1 is the main metric. In round 1 accuracy rises but F1 does not. In round 2 the F1 interval is above zero for M3, M4 and M8. In round 3 it is above zero for M3 and M4. After a Holm correction over all 36 comparisons, the F1 gains of M3 (rounds 2 and 3) and M4 (round 2) stay significant.

See `results/summary_all.md` for the tables of rounds 1 and 2 and `study/round3/final/` for round 3.


## Later studies

All studies after round 2 are in `experiments/`. `experiments/README.md` has a table with the question and the result of each folder.
The scripts read their paths from the environment variables in the section How to start.

## Folders of the first two rounds

| Path | Content |
|---|---|
| `scalpel/` | The tool. |
| `tests/` | Engine tests and the scripted test of the API loop. |
| `study/round3/` | Round 3: `RULE.md`, `select_recipe.py`, `final/` (frozen holdout run), `out/`. |
| `study/` | `battery.py` (diagnostics), `protocol.py` (round 1 recipes), `r2_protocol.py` (round 2 recipes), `overlap.py`, `show_samples.py`, `aggregate.py` (round 1 tables), `aggregate2.py` (`results/summary_all.*` from both rounds), `verify_final.py` (independent check with scikit-learn), `verify_sample.py` (check on a random sample with a new forward pass), `m14_sub.py` and `r2_m14_extra.py` (sub-model edits in Model14), `m15_feats.py` and `m15_run.sh` (Model15), `r2_m0_probe.py` and `r2_m0_diag.py` (probes of Model0). |
| `tokenizers/` | `bert/vocab.txt`, `roberta/vocab.json`, `roberta/merges.txt`. |
| `results/` | `summary_all.md`, `summary_all.json`, `verify_final.json`. |
| `bundle/` (local) | Data bundle made by `scalpel.prepare`, with the cached outputs of the original models. |
| `bundle_bert/`, `bundle_roberta/`, `bundle_codebert/` (local) | Bundles of Model6, Model7 and Model15. |
| `runs/M*/` (local) | Records of the round 1 sessions: `journal.jsonl`, `FINAL.json`, `final_predictions.npz`, edited checkpoint (M0 to M5, M8, M12, M13). M6, M7, M14 and M15 hold records only. Use a new folder for a new session. |
| `runs/R2_M*/` (local) | Records of the round 2 sessions: `journal.jsonl`, `FINAL.json`, `final_predictions.npz`, `config.json`. No edited checkpoint. `study/r2_protocol.py` and `study/protocol.py` make the edits again. |

`raw_test.json` is not in the three new bundle folders. It is equal to `bundle/raw_test.json`. Copy it from
`bundle/` into `bundle_bert/`, `bundle_roberta/` and `bundle_codebert/` before `show_sample` is used.

The npz files are compressed (`numpy.savez_compressed`). `numpy.load` reads them as usual. The base features
of Model14 are split in three files because of the size limit: `bundle/base_feats_M14_a.npz` (head, twin_b),
`_b.npz` (twin_a), `_c.npz` (msg). Merge them into one `base_feats_M14.npz` before a session of Model14:
`np.savez(path, **{k: v for f in 'abc' for k, v in np.load('base_feats_M14_%s.npz' % f).items()})`.

The study scripts read `SCALPEL_RUNS`, `SCALPEL_BUNDLE` and `SCALPEL_ARCHIVE`. The defaults are `runs/`,
`bundle/` and `../model-archive/`.

To load an edited checkpoint in a notebook of the first article, put `runs/M3/edited_model_TwinTransformer.pth`
in the place of `model_TwinTransformer.pth`.

## Tools

Instruments (read only): `overview`, `metrics`, `error_census`, `slice_metrics`, `list_errors`,
`show_sample`, `branch_attribution`, `token_attribution`, `vocab_search`, `untrained_summary`,
`token_effect`, `effect_by_frequency`, `solo_probe`, `row_neighbors`, `unit_report`, `bias_scan`,
`weight_read`.

Edits: `edit_embedding_rows` (blend, mean_of, mean_trained, zero, pad, scale, compose, nearest_numeric),
`edit_tensor` (set, add, scale on a slice), `edit_feature_gain`, `edit_branch_gain`, `edit_recenter`,
`edit_rank1` (closed-form rank-one edit of a head layer).

Control: `evaluate`, `commit`, `rollback`, `finalize`.

## Files of a run folder

| File | Content |
|---|---|
| `journal.jsonl` | Each tool call, edit, commit and rollback with arguments and results. |
| `FINAL.json` | Holdout result: metrics, McNemar test, bootstrap intervals, AUC, weight changes. |
| `edited_model_*.pth` | Edited checkpoint. Same keys as the original file. |
| `final_predictions.npz` | Labels, parts, predictions and logits of the original and edited weights. |

## Add a model

Add a class to `scalpel/models.py` with `STAGES`, `stage_of`, `run_stage`, `HEAD_LINEARS`, `OUT_BIAS` and
`DESCRIPTION`, and add it to `REGISTRY`.

## License

Free for noncommercial use (research, teaching, personal use) under the PolyForm Noncommercial License 1.0.0; keep the copyright notice in `LICENSE`. Commercial use needs a paid license from the author. See `LICENSE`. To cite this work, see `CITATION.cff`.
