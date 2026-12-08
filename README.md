# Scalpel

Scalpel is a tool for Weight-Space Programming (WSP) of trained classifiers. An LLM agent, or a person,
reads diagnostics of a trained PyTorch model and writes new values directly into its weights. No gradient
training is used. Scalpel works with any PyTorch classifier and any dataset: a short task file connects
them to the tool.

The safeguards are enforced by the tool, not left to the agent:

- the test data are split into a **diag** part (the agent reads samples), a **guard** part (aggregate
  metrics only) and a sealed **holdout** part;
- an edit is kept (`commit`) only if the guard metric (MCC, F1, accuracy or macro F1) does not fall on diag
  and on guard;
- the holdout part is read once, by `finalize`, and the session is then locked;
- every tool call, edit, commit and rollback is written to a journal.

This branch (`tool`) holds the tool. The study that used it on security-patch classifiers, with all scripts
and results, is in the branch [`experiments`](https://github.com/Adamonia/scalpel-weight-editing-for-patchrnn/tree/experiments).

## Install

Python 3.9 or newer.

```
git clone -b tool https://github.com/Adamonia/scalpel-weight-editing-for-patchrnn scalpel
cd scalpel
pip install .               # torch and numpy
pip install ".[agent]"      # also the anthropic package, for the built-in agent loop
```

After the install, the command `scalpel` is available. `python -m scalpel` does the same.

## Quick start (example, about one minute on a CPU)

The folder `examples/tiny_text` has a small text classifier with a known defect: 800 rows of its embedding
table were never trained and keep their random start values.

```
python examples/tiny_text/train.py                 # makes model.pt and data.npz (about 15 s)
scalpel init --run runs/tiny --task examples/tiny_text/task.py
scalpel call --run runs/tiny overview
scalpel call --run runs/tiny row_stats '{"name": "embed.weight"}'
scalpel call --run runs/tiny edit_rows '{"name": "embed.weight", "mode": "zero", "select": {"count_max": 0}}'
scalpel call --run runs/tiny evaluate
scalpel call --run runs/tiny commit '{"rationale": "rows that training never changed are random"}'
scalpel call --run runs/tiny finalize
```

On the holdout, the accuracy changes from about 87 % to about 95 %. On Windows `cmd`, write the JSON
arguments with double quotes outside and escaped quotes inside, for example `"{\"name\": \"embed.weight\"}"`.

## Use your own model and data: the task file

A task file is a Python file with two functions. It can import modules from its own folder, and relative
paths in it are relative to its folder.

```python
# my_task.py
import numpy as np
import torch
from my_model import MyClassifier

def load_model():                       # a trained torch.nn.Module
    m = MyClassifier()
    m.load_state_dict(torch.load('model.pt', map_location='cpu'))
    return m

def load_data():                        # the test data only
    d = np.load('test.npz')
    return {
        'inputs': d['x'],               # array (N, ...), or a dict of arrays, for example
                                        # {'input_ids': ..., 'attention_mask': ...}
        'y': d['y'],                    # int labels (N,)
        # optional:
        # 'part': ...                   # 0 diag, 1 guard, 2 holdout; else a random split is made
        # 'counts': {'embed.weight': c} # training count of each row of an embedding table
        # 'class_names': [...]
    }

# optional
def forward(model, batch):              # default: model(**batch) for a dict, else model(batch)
    return model(batch)                 # logits (B, classes); outputs with .logits also work
def describe(i):                        # text that show_sample and list_errors give for row i
    return '...'
```

Hugging Face models work without a `forward` function: give the tokenized inputs as a dict.
`counts` is optional, but the row instruments and the `shrink` and `count_max` options need it: count how often
each token occurs in the training data, for example with `np.bincount(train_ids.ravel(), minlength=vocab_size)`.

Then:

```
scalpel init --run runs/my --task my_task.py --guard-metric f1     # options: --split 0.3 0.2, --seed, --device
```

## Run an LLM agent

`scalpel call` is the interface for any agent that can run shell commands: give the agent this README and
tell it to use only `scalpel call`. With `--actor NAME`, the journal records the agent name.

The built-in loop uses the Claude API. Set `ANTHROPIC_API_KEY` first.

```
scalpel agent --run runs/my --llm claude-opus-5-5 --max-turns 60
```

The system prompt (`scalpel/agent.py`) gives the data protocol and the procedure, but no hypothesis about
what to look for. `run_agent(..., system_prompt=...)` in Python uses your own prompt.

## Tools

`scalpel tools` prints a description of each tool. The arguments are in `scalpel/tools.py`.

| Kind | Tool | What it does |
|---|---|---|
| Read | `overview` | Parameter names and shapes, modules, classes, split sizes, metrics. |
| | `metrics`, `per_class` | Metrics of diag or guard; recall and confusion row of each class. |
| | `list_errors`, `show_sample` | Misclassified diag samples; one diag sample with logits and description. |
| | `weight_read`, `weight_stats` | One parameter (statistics and a slice); short statistics of all parameters. |
| | `row_stats` | Row norms of a 2-D parameter, grouped by training count. |
| | `activation_stats` | Output statistics of one module on diag samples, with dead units. |
| | `logit_shift_scan` | Diag metrics if a constant were added to one class logit. |
| Edit | `edit_tensor` | Set, add or scale a slice of any parameter. |
| | `edit_rows` | Zero, scale, replace by the mean, or shrink by c/(c+k) rows of a 2-D parameter. |
| | `edit_lowrank` | Replace a 2-D parameter by its best rank-r copy (SVD). |
| Control | `evaluate`, `commit`, `rollback`, `finalize` | Test pending edits; keep them (guard rule); remove them; holdout test. |

Every edit is stored as JSON and replayed on the original weights, so a session can always be reloaded.

## Files of a session folder

| File | Content |
|---|---|
| `config.json` | Task file, split, guard metric and limits. |
| `state.json` | Committed and pending edits, counters, lock. |
| `journal.jsonl` | Each tool call with its arguments and result. |
| `FINAL.json` | Holdout result: metrics before and after, McNemar test, paired bootstrap intervals and p-values, weight changes. |
| `final_predictions.npz` | Holdout ids, labels, and logits of the original and the edited weights. |
| `edited_model.pt` | State dict of the edited model, with the same keys as the original. |
| `transcript.jsonl` | Messages of the built-in agent loop. |

## Python use

```python
from scalpel import Session, dispatch
s = Session.create('runs/my', 'my_task.py', guard_metric='f1')
print(dispatch(s, 'overview'))
```

## Tests

```
python tests/test_session.py        # session rules, all edits and instruments (about 30 s on a CPU)
python tests/test_agent_loop.py     # agent loop with a scripted client, no network and no API key
```

## Citation

If you use Scalpel, please cite the article in `CITATION.cff`.

## License

Free for noncommercial use (research, teaching, personal use) under the PolyForm Noncommercial License 1.0.0;
keep the copyright notice in `LICENSE`. Commercial use needs a paid license from the author. See `LICENSE`.
