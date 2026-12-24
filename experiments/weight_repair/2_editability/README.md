# 2. Editability of text representations
Question: which text representation (word, subword, character) lets an editor write new meaning into a frozen classifier?
English intent classifiers (Leyzer), new language Polish, 5 seeds for each representation. Plan: `PROTOCOL.md` (hash in `FREEZE.sha`). Results: `results.txt`.

Result. The edit raises macro F1 by about 50 to 55 points over the original model. Against a dictionary at the input it wins for word (+11.0) and
character (+7.8), but not for subword (+1.2, p = 0.48). Gradient fine-tuning with labels is better. This line was not continued as the main idea.
The operation `compose` (write a weighted sum of rows into other rows) is in `scalpel_compose_rows.patch`; it is not part of the tool.
