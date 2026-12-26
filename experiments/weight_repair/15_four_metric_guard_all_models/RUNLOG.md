Study 15: inputs, labels and weights of all 30 folders checked against the models before the start (sub-word lists: same sets, other order, same logits).
x01: diagnosis has 124 words (limit 120).
x06: diagnosis has 125 words.
x04, x05, x08, x09: diagnoses with 123 to 126 words. x04 shortened its own file after the end; the graded text is the one that was sent.
x07, x11: diagnoses with 123 and 125 words.
Tool servers of x02, x03 and x13 were stopped by the operating system (out of memory; the kernel log names the process). No server output had been lost: the state is saved after each commit. x13 was restarted before the first call of its agent. x02 and x03 (photograph models) are restarted later, one at a time, with the saved state and the same number of guard checks left; the same agents then go on.
x14: 123 words. Costs of the first parts: x02 91233 tokens, 10 calls, 1119970 ms; x03 99142 tokens, 15 calls, 929999 ms.
x15: 125 words. x02 and x03 finished after the restart; tokens are the final context size, calls and time are the sum of both parts.
x20: 126 words. x17: one analysis script used automatic differentiation once to measure the input sensitivity (reported by the agent; no training, edit not derived from it).
x27, x28, x29: 121 words.
x08 also used gradients of the output in one analysis script (found by a search in all scripts; healthy model, no edit).
