import torch, numpy as np
import model as M
from model import load, forward, diag
m = load(); x, y, names, text = diag(); y = np.asarray(y)
xb = x[:100]
with torch.no_grad():
    a = forward(m, xb)
    orig = M.stored
    M.stored = lambda w, bits=5: w
    b = forward(m, xb)
    M.stored = orig
print("logit max abs diff quant vs float:", float((a-b).abs().max()), "logit std", float(a.std()))
print("acc quant (first100):", float((a.argmax(1).numpy()==y[:100]).mean()), "acc float:", float((b.argmax(1).numpy()==y[:100]).mean()))
print("agreement:", float((a.argmax(1)==b.argmax(1)).float().mean()))
