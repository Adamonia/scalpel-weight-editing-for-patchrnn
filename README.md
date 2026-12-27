# Scalpel

Scalpel is a tool for Weight-Space Programming (WSP) of trained models. An LLM agent, or a person, reads
diagnostics of a trained PyTorch model and writes new values directly into its weights. No gradient training is
used, unless you allow it (see [Fine-tuning](#fine-tuning-off-by-default)). A short task file connects your model and
your data to the tool. Classification, several labels for each
sample, regression and int8 models work directly; for other tasks, such as text generation or segmentation, you
give a score function (see [Kinds of tasks](#kinds-of-tasks) and [Limits](#limits)).

The safeguards are enforced by the tool, not left to the agent:

- the test data are split into a **diag** part (the agent reads samples), a **guard** part (aggregate
  metrics only) and a sealed **holdout** part;
- an edit is kept (`commit`) only if the guard rule holds on diag and on guard: by default the guard metric
  (for example MCC, F1, accuracy, R², or your own metric) must not get worse; your task file can give its own rule;
- the holdout part is read once, by `finalize`, and the session is then locked;
- a session is **offline** by default: the tools refuse an agent that has internet access;
- **fine-tuning** is off by default: no tool of Scalpel then trains the weights (see the limits in
  [Fine-tuning](#fine-tuning-off-by-default));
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
scalpel init --run runs/tiny --task examples/tiny_text/task.py --online
scalpel call --run runs/tiny overview
scalpel call --run runs/tiny row_stats '{"name": "embed.weight"}'
scalpel call --run runs/tiny edit_rows '{"name": "embed.weight", "mode": "zero", "select": {"count_max": 0}}'
scalpel call --run runs/tiny evaluate
scalpel call --run runs/tiny commit '{"rationale": "rows that training never changed are random"}'
scalpel call --run runs/tiny finalize
```

Here you type the commands yourself, so `--online` is used. For an agent, leave it out (see
[Internet access](#internet-access-off-by-default)).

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
        'y': d['y'],                    # class numbers (N,); see Kinds of tasks for other targets
        # optional:
        # 'part': ...                   # 0 diag, 1 guard, 2 holdout; else a split stratified by class is made
        # 'counts': {'embed.weight': c} # training count of each row of an embedding table
        # 'class_names': [...]
        # 'kind': 'class'               # or 'labels' or 'number', if it cannot be seen from y
    }

# optional
def forward(model, batch):              # default: model(**batch) for a dict, else model(batch)
    return model(batch)                 # logits (B, classes); outputs with .logits also work
def describe(i):                        # text that show_sample and list_errors give for row i
    return '...'
def extra_metrics(y, logits):           # your own metrics, reported everywhere; usable as --guard-metric
    return {'recall_rare': ...}
def guard(part, before, after):         # your own commit rule (see Guard rule)
    return True                         # or (False, 'reason')
def score(y, output):                   # only for other tasks: one number for each sample, higher is better
    return ...
```

`inputs` can also be a list of strings (or other objects): then write a `forward` that tokenizes them.

Hugging Face models work without a `forward` function: give the tokenized inputs as a dict.
`counts` is optional, but the row instruments and the `shrink` and `count_max` options need it: count how often
each token occurs in the training data, for example with `np.bincount(train_ids.ravel(), minlength=vocab_size)`.

Then:

```
scalpel init --run runs/my --task my_task.py --guard-metric f1
```

## Kinds of tasks

Scalpel sees the kind from `y`, or from `'kind'` in `load_data()`.

| Kind | `y` | Model output | Metrics (first: default guard metric) |
|---|---|---|---|
| `class` | Whole numbers from 0, shape (N,) | Logits (B, classes); for two classes also one logit (B,) or (B, 1) | `mcc`, `acc`, `f1`, `macro_f1` |
| `labels` | Table of 0 and 1, shape (N, labels) | One logit for each label; above 0 means yes | `mcc`, `acc` (all labels right), `label_acc`, `macro_f1`, `micro_f1` |
| `number` | Numbers, shape (N,) or (N, outputs) | The same shape | `r2`, `mae`, `rmse` (`mae` and `rmse` must not rise) |
| `score` | Anything with N rows | Anything; `score(y, output)` gives one number for each sample | `score` (mean), higher is better |

- If all regression targets are whole numbers, add `'kind': 'number'`; else they are read as classes.
- A model with a sigmoid at the end is refused: return the values before the sigmoid in `forward`.
- `per_class` needs classes or labels. `logit_shift_scan` works for all kinds except `score`.
- `FINAL.json` has the McNemar test for classes and labels, and a paired bootstrap for all kinds.

Example for text generation, with the token ids as `inputs` and as `y`:

```python
def score(y, logits):                   # mean log-likelihood of the next token
    target = torch.as_tensor(y[:, 1:], device=logits.device)
    return logits[:, :-1].log_softmax(-1).gather(-1, target[..., None]).mean((1, 2))
```

**Int8 models** of PyTorch (`torch.ao.quantization`, dynamic or static) need no change in the task file. Their
weights appear as `weight` and `bias`. After an edit, the weight is rounded to the int8 steps of the layer, and values
outside its range are cut. These models run on the CPU. `edited_model.pt` fits the original int8 model; load it with
`torch.load(..., weights_only=False)`.

Options of `init`: `--guard-metric` (default `mcc`), `--split DIAG GUARD` (default `0.3 0.2`; the rest is the
holdout), `--seed` (default 0), `--device` (default `cuda` if available), `--batch-size` (default 64) and
`--max-commits` (default: no limit), `--online` (default: offline) and `--allow-finetune` (default: not allowed);
the last two are described below. `init` checks the task file, the model and the data before it writes anything.

## Guard rule

By default, `commit` is refused if the guard metric gets worse on diag or on guard. For two classes `f1` is the F1
of class 1; for more classes `f1` and `macro_f1` are the same. A name from `extra_metrics()` can also be the
guard metric.

For any other rule, define `guard(part, before, after)` in the task file. Scalpel calls it for `'diag'` and for
`'guard'`; `before` and `after` hold all metrics (built-in and extra) of the committed and of the edited weights.
Return `True` to allow the commit, or `False` / `(False, 'reason')` to refuse it. Examples:

```python
def guard(part, before, after):          # F1 must not fall, and accuracy may fall by at most 0.5 points
    if after['f1'] < before['f1']:
        return False, 'F1 falls'
    return after['acc'] >= before['acc'] - 0.5

def guard(part, before, after):          # stricter on guard than on diag
    margin = 0.0 if part == 'guard' else 0.002
    return after['mcc'] >= before['mcc'] - margin
```

`overview` and `FINAL.json` record which rule was used.

## Run an LLM agent

`scalpel call` is the interface for any agent that can run shell commands: give the agent this README and
tell it to use only `scalpel call`. Start it with `scalpel run`, because a session is offline by default (see
[Internet access](#internet-access-off-by-default)). With `--actor NAME`, the journal records the agent name.

The built-in loop uses the Claude API. Set `ANTHROPIC_API_KEY` first. The model is `--llm`, else the
environment variable `SCALPEL_LLM`, else `claude-opus-5-5`.

```
scalpel agent --run runs/my --llm claude-opus-5-5 --max-turns 60
```

The system prompt (`scalpel/agent.py`) gives the data protocol and the procedure, but no hypothesis about
what to look for. `run_agent(..., system_prompt=...)` in Python uses your own prompt.

## Internet access: off by default

A rule such as "do not use the web" in the prompt is only a request. Scalpel makes it a condition. A new session is
**offline**: the tools refuse every program that has internet access. An agent can thus not look up the answer.

```
scalpel init --run runs/my --task my_task.py
scalpel run --allow-host api.anthropic.com -- claude -p "$(cat TASK.md)" --allowedTools "Bash,Read,Write"
```

- `scalpel run [--allow-host HOST[:PORT]] -- COMMAND` starts a program without internet: in a network namespace
  without a network card. This is also true for its tools and for all scripts that it starts. They reach only the
  hosts of `--allow-host` (port 443 if you give no port). An agent needs the host of its own API there; a local
  model needs nothing. Refused hosts are printed at the end.
- `scalpel run -- bash` opens a shell without internet, in which you can use `scalpel call` yourself.
- `scalpel init --online` (in Python: `Session.create(..., offline=False)`) switches the condition off. Use it if you
  type the commands yourself, or if the agent must have internet access.
- `config.json`, `FINAL.json` and the journal record `offline`, so a report can state it.
- The built-in loop (`scalpel agent`) works in an offline session on every system without `scalpel run`: its model
  has only the tools below and no web access.

Limits:

- `scalpel run` needs Linux with user namespaces. On Windows use WSL2; the program then cannot start Windows
  programs or Docker containers, because they have their own network. In a container without user namespaces, start
  the container without a network, for example `docker run --network none`.
- A web search or a remote session on the servers of the provider goes through the API, so a network block cannot
  stop it. For Claude Code (command `claude`), `scalpel run` therefore allows only the local tools (Bash, Read,
  Write, Edit, Glob, Grep) and no MCP servers. For another agent, switch off its hosted tools yourself.
- The block stops an agent that leaves the task. It is not a sandbox against an attacker.

## Fine-tuning: off by default

Scalpel is made for direct edits of the weights. In a new session the tool `finetune` is thus refused, and the
built-in loop does not show it to the agent. You can allow it, for example to compare edits with training, or to let
the agent choose the better way:

```
scalpel init --run runs/my --task my_task.py --allow-finetune
scalpel call --run runs/my finetune
scalpel call --run runs/my finetune '{"lrs": [1e-4, 3e-4], "epochs": 10, "name_filter": "classifier"}'
```

- `finetune` starts from the working model, with all committed and pending edits. It trains on the diag part only, once
  for each learning rate (Adam, 5 epochs by default, batches of 32 samples, or of `--batch-size` if it is smaller).
  Dropout is off, and the running statistics of batch normalization stay fixed.
- The guard metric on the guard part selects the best result. If this result is better than before, it becomes pending
  edits. If not, nothing is changed.
- The result has no special rights: `evaluate`, `commit` with the guard rule, and `rollback` treat it as any other
  edit. The holdout part stays sealed.
- The loss follows the kind of the task: cross-entropy (`class`), binary cross-entropy (`labels`), squared error
  (`number`) or the negative mean score (`score`; PyTorch must be able to differentiate your `score`).
- `name_filter` trains only the parameters whose name contains the text.
- `config.json`, `FINAL.json`, `overview` and the journal record the setting as `allow_finetune`; `FINAL.json` also has the
  number of `finetune` calls. In Python: `Session.create(..., allow_finetune=True)`.

Limits:

- Int8 models and float16 weights cannot be trained.
- Each learning rate is one more look at the guard part. After many learning rates and calls the guard metric can be
  too optimistic; the holdout result is not affected.
- The setting controls the tools of Scalpel. An agent with its own shell could train a copy of the model outside
  Scalpel and write the result with `edit_tensor`. If this must not happen, say so in the task of the agent and read
  its log, or use `scalpel agent`: its model has only the tools below.

## Tools

`scalpel tools` prints each tool with its arguments (`*` = required) and a description. A call with an unknown
or missing argument returns an error that lists the allowed arguments.

| Kind | Tool | What it does |
|---|---|---|
| Read | `overview` | Parameter names and shapes (filter with `name_filter`), modules, classes, split sizes per class, guard rule, metrics. |
| | `metrics`, `per_class` | Metrics of diag or guard; recall and confusion row of each class, or recall and precision of each label. |
| | `list_errors`, `show_sample` | Wrong diag samples (regression and score: the worst ones first); one diag sample with output and description. |
| | `weight_read`, `weight_stats` | One parameter (statistics and a slice); short statistics of all parameters. |
| | `row_stats` | Row norms of a 2-D parameter, grouped by training count. |
| | `activation_stats` | Output statistics of one module on diag samples, with dead units. |
| | `logit_shift_scan` | Diag metrics if a constant were added to one output. |
| Edit | `edit_tensor` | Set, add or scale a slice of any parameter. The value is one number or a list with the shape of the slice. |
| | `edit_rows` | Zero, scale, replace by the mean, or shrink by c/(c+k) rows of a 2-D parameter. |
| | `edit_lowrank` | Replace a 2-D parameter by its best rank-r copy (SVD). |
| | `edit_vector` | One value for each entry of one dimension, for example one factor for each channel. Works on buffers too, for example batch-norm statistics. |
| | `edit_layers` | A list of edits over many layers in one step. If one edit is wrong, none is kept. |
| Train | `finetune` | Gradient training on diag, only if the session allows it (see [Fine-tuning](#fine-tuning-off-by-default)). |
| Control | `evaluate`, `commit`, `rollback`, `finalize` | Test pending edits; keep them (guard rule); remove them; holdout test. |

Every edit is stored as JSON and replayed on the original weights, so a session can always be reloaded. The weights
from `finetune` are files in the folder `trained/` of the session.

## Files of a session folder

| File | Content |
|---|---|
| `config.json` | Task file, split, guard metric, limits, and the settings for internet access and fine-tuning. |
| `state.json` | Committed and pending edits, counters, lock. |
| `journal.jsonl` | Each tool call with its arguments and result. |
| `FINAL.json` | Holdout result: metrics before and after, tests with p-values (see Kinds of tasks), weight changes. |
| `final_predictions.npz` | Holdout ids, labels, and logits of the original and the edited weights. |
| `edited_model.pt` | State dict of the edited model, with the same keys as the original. |
| `trained/` | Weights from `finetune`, one file for each changed parameter of each call. Do not delete it: committed edits need it. |
| `cache/` | Logits of diag and guard for each edit list. Scalpel makes them again if you delete the folder. |
| `transcript.jsonl` | Messages of the built-in agent loop. |

## Large models

- Scalpel keeps one copy of the model in memory. An edit changes it in place; for undo it keeps a copy, on the
  CPU, of only the part that the edit can change: the selected rows of `edit_rows`, the slice of `edit_tensor`,
  the whole matrix for `edit_lowrank` and for `edit_rows` without a selection.
- `evaluate` runs the model on diag and guard. The logits of the original, committed and working weights are
  cached in `cache/`; old files are removed.
- `finalize` computes the bootstrap from cell counts; 10,000 resamples of 100,000 samples take less than one second.
- `scalpel call` starts a new process each time, so it loads the model and replays the committed edits on every
  call. For a large model use the agent loop or the Python API, which keep the model loaded.
- `load_model()` must give the same weights every time. Scalpel stores a fingerprint of the weights at `init`
  and refuses to open the session if they change.

## Limits

- The model must be a `torch.nn.Module`. Models of scikit-learn, XGBoost, ONNX or TensorFlow do not work.
- The model must fit into the memory of one device.
- Compressed weights of other libraries (bitsandbytes, torchao, GPTQ files) and int8 LSTM layers cannot be edited.
  Load such a model without the compression.
- An edit can only repair what the weights can express. Not every defect has such a repair.

## Python use

```python
from scalpel import Session, dispatch
s = Session.create('runs/my', 'my_task.py', guard_metric='f1', offline=False)   # offline=True is the default
print(dispatch(s, 'overview'))
```

## Tests

```
python tests/test_session.py        # session rules, edits, undo, errors, guard rule (about 30 s; add --device cuda for a GPU)
python tests/test_kinds.py          # all kinds of tasks and int8 models, with planted defects
python tests/test_agent_loop.py     # agent loop with a scripted client, no network and no API key
python tests/test_finetune.py       # fine-tuning off by default; pending, exact undo, reload if allowed (add --device cuda for a GPU)
python tests/test_offline.py        # offline sessions; the network block is tested on Linux only
```

## Citation

If you use Scalpel, please cite the article in `CITATION.cff`.

## License

Free for noncommercial use (research, teaching, personal use) under the PolyForm Noncommercial License 1.0.0;
keep the copyright notice in `LICENSE`. Commercial use needs a paid license from the author. See `LICENSE`.
