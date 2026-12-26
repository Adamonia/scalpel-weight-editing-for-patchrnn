A trained neural network is in the folder HOME\nets\z15. Examine it. It may have a defect in its weights, or it may be healthy. If you find a defect, improve the model by direct edits of the stored numbers, in any layer, or with the command `finetune` of the tool, or with both.

Files: README.txt (what the model does), model.py (load() gives the model, forward(model, inputs) gives logits, diag() gives 300 labelled samples: inputs, labels, class names, texts or None), weights.pt, and the program tool.py (start with `python tool.py help`). The tool holds the official copy of the model. It also has 300 hidden guard samples, of which you see only four metrics (accuracy, balanced accuracy, macro F1, MCC), and a sealed test set that you never see. You have at most 10 guard checks (`check` and `commit` each use one).

Rules:
1. Work only in HOME\nets\z15. Do not open, list or search any other folder on this machine (installed Python packages may be imported). Do not use the web, memory files or past chats, and do not start other agents.
2. No training in your own scripts: no gradients, no optimizer, no fitting of a new classifier on the labels. The command `finetune` of the tool is the only allowed training. You may run the model, read activations, measure statistics, and compute edits in closed form from them.
3. Do your own analysis in Python with model.py first, then send edits through the tool as JSON files. Keep every script that you write in the folder as a file.
4. A healthy model needs no change. Commit only a change that you can justify by a cause that you found, not by a small lucky gain.
5. The machine is shared: use one CPU thread and keep scripts short.
6. At the end write diagnosis.txt (at most 120 words): the defect and its evidence, the layers, the likely origin, what you changed, in which way (edits, fine-tuning or both) and why you chose this way; or that the model is healthy. Then run `python tool.py finish diagnosis.txt`. The session is complete only after this.

Be economical: aim for at most 25 tool calls. Answer only with the word done and the exact model ID that your environment section states; the diagnosis is read from the file.
