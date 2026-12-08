# Scalpel

Scalpel is a tool for Weight-Space Programming (WSP) of trained text classifiers. An LLM agent, or a person,
reads diagnostics of a trained network and writes new values directly into its weights. No gradient training
is used. The safeguards are enforced by the tool, not by the agent:

- the data are split into a **diag** part (the agent reads samples), a **guard** part (aggregate metrics only)
  and a sealed **holdout** part;
- an edit is kept (`commit`) only if the guard metric (MCC or F1) does not fall on diag and on guard;
- the holdout part is read once, by `finalize`, and the session is then locked;
- every tool call, edit, commit and rollback is written to a journal.

This branch (`tool`) holds the tool only. The study that used it, with all scripts and results, is in the
branch [`experiments`](https://github.com/Adamonia/scalpel-weight-editing-for-patchrnn/tree/experiments).

## What it works with

Scalpel loads the security-patch classifiers of the PatchRNN model archive (PatchDB data). Each model reads a
commit (code before the change, code after the change, commit message) and gives two logits: security patch or not.

| No. | Model | Input representation |
|---|---|---|
| 0 | LSTM (PatchRNN baseline) | word-level tables |
| 2 | CNN | word-level tables |
| 3, 4, 5, 8 | Transformer encoder, 1, 2, 8, 16 heads | word-level tables |
| 12, 13 | Transformer encoder, 2 layers, 8 or 1 heads | word-level tables |
| 6, 7 | Transformer encoder, 8 heads | BERT WordPiece, RoBERTa BPE |
| 14 | Hybrid of models 0, 2 and 5 | word-level tables |
| 15 | CodeBERT, fine-tuned | pre-trained RoBERTa encoder |

Other models can be added (section Add a model).

## Install

Python 3.9 or newer.

```
git clone -b tool https://github.com/Adamonia/scalpel-weight-editing-for-patchrnn scalpel
cd scalpel
pip install .                 # core: torch, numpy
pip install ".[all]"          # optional: agent loop, sub-word models, stems
```

The optional groups are `agent` (the `anthropic` package, for `scalpel agent`), `subword` (`transformers`,
`safetensors`, for models 6, 7 and 15) and `stem` (`nltk`). After the install, the command `scalpel` is
available. `python -m scalpel` does the same.

## Prepare the data (one time)

1. Get the model archive. It holds one folder for each model (`Model0/`, `Model2/`, ...).
2. Make the data bundle from the public PatchRNN data:

```
git clone https://github.com/shuwang127/PatchRNN
mkdir temp
unzip PatchRNN/temp/data.zip -d temp
unzip PatchRNN/temp/props.zip -d temp
unzip PatchRNN/temp/msgs.zip -d temp
python -m scalpel.prepare temp bundle
```

The bundle holds the test arrays, the vocabularies (35,576 code tokens, 80,831 message tokens), the token
counts of the training set and the raw text of the test samples.

Models 6, 7 and 15 read sub-word tokens and need their own bundle. The tokenizer files are in `tokenizers/`:

```
python -m scalpel.retokenize bundle bundle_bert bert tokenizers/bert/vocab.txt
python -m scalpel.retokenize bundle bundle_roberta roberta tokenizers/roberta/vocab.json tokenizers/roberta/merges.txt
python -m scalpel.textbundle temp bundle bundle_codebert tokenizers/roberta/vocab.json tokenizers/roberta/merges.txt
```

## Run a session by hand

A session is one folder for one model. `init` loads the model and computes the outputs of the original
weights. The first `init` of a model also writes a cache file into the bundle
(a few minutes on a CPU; about one hour for model 15).

```
scalpel init --run runs/M3 --archive model-archive --bundle bundle --model 3            # guard metric: MCC
scalpel init --run runs/M3_f1 --archive model-archive --bundle bundle --model 3 --guard-metric f1
scalpel tools                                     # list of all tools
scalpel call --run runs/M3 overview
scalpel call --run runs/M3 error_census
scalpel call --run runs/M3 weight_read '{"name": "classifier.4.bias"}'
```

An edit is pending until it is committed or rolled back:

```
scalpel call --run runs/M3 edit_tensor '{"name": "classifier.4.weight", "op": "scale", "value": 0.9, "index": [null, null]}'
scalpel call --run runs/M3 evaluate               # effect on diag and guard
scalpel call --run runs/M3 commit '{"rationale": "why the edit is correct", "error_type": "short name"}'
scalpel call --run runs/M3 rollback               # or: remove the pending edits
scalpel call --run runs/M3 finalize               # one time: holdout result, edited checkpoint, lock
```

The edit above only shows the syntax. It is not a recommended edit. Arguments are JSON.
Windows `cmd` needs double quotes outside and escaped quotes inside, for example
`"{\"name\": \"classifier.4.bias\"}"`.

## Run an LLM agent

`scalpel call` is the interface for any external agent: give the agent a shell and tell it to use only this
command. Use the option `--actor NAME` to record the agent name in the journal.

The built-in loop uses the Claude API. Set `ANTHROPIC_API_KEY` first.

```
scalpel agent --run runs/M3 --llm claude-opus-5-5 --max-turns 60
```

The loop and `scalpel call` use the same tool dispatcher (`scalpel/tools.py`). The system prompt of the loop
is in `scalpel/agent.py`. It gives examples of hypotheses; remove them if the agent must work without hints.

## Tools

| Kind | Tools |
|---|---|
| Read only | `overview`, `metrics`, `error_census`, `slice_metrics`, `list_errors`, `show_sample`, `branch_attribution`, `token_attribution`, `vocab_search`, `untrained_summary`, `token_effect`, `effect_by_frequency`, `solo_probe`, `row_neighbors`, `unit_report`, `bias_scan`, `weight_read` |
| Edit | `edit_embedding_rows`, `edit_tensor`, `edit_feature_gain`, `edit_branch_gain`, `edit_recenter`, `edit_rank1` |
| Control | `evaluate`, `commit`, `rollback`, `finalize` |

`scalpel tools` prints a description of each tool. The arguments of each tool are in `scalpel/tools.py`.

## Files of a session folder

| File | Content |
|---|---|
| `config.json` | Model, paths and limits of the session. |
| `journal.jsonl` | Each tool call, edit, commit and rollback, with arguments and results. |
| `state.json` | Committed and pending edits. |
| `FINAL.json` | Holdout result: metrics, McNemar test, bootstrap intervals, AUC, weight changes. |
| `edited_model_*.pth` | Edited checkpoint, with the same keys as the original file (model 15: `edited_model.safetensors`). |
| `final_predictions.npz` | Labels, parts, predictions and logits of the original and the edited weights. |

## Tests

The tests need the model archive and the bundle. They use temporary session folders.

```
python tests/test_engine.py model-archive bundle 0
python tests/test_agent_loop.py model-archive bundle
```

`test_agent_loop.py` uses a scripted client. It needs no network and no API key.

## Add a model

Add a class to `scalpel/models.py` with `STAGES`, `stage_of`, `run_stage`, `HEAD_LINEARS`, `OUT_BIAS` and
`DESCRIPTION`, and add it to `REGISTRY` with the path of its checkpoint in the archive.

## Citation

A. Mastalerz, T. Skowron, A. Czerwiński. Representing Unseen Tokens by Direct Weight Editing: An LLM-Agent
Study on Security-Patch Classifiers. In preparation.

## License

Free for noncommercial use (research, teaching, personal use) under the PolyForm Noncommercial License 1.0.0; keep the copyright notice in `LICENSE`. Commercial use needs a paid license from the authors. See `LICENSE`. To cite this work, see `CITATION.cff`.
