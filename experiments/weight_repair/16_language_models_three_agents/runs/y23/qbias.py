import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import torch.nn.functional as F
import model as M
from lean import load_lean
from collections import Counter
torch.set_num_threads(1)
m, sd = load_lean()
for L in range(12):
    b = sd[f'layers.{L}.q.bias']
    print(f"L{L} q.bias n|b|>0.6={int((b.abs()>0.6).sum())} n|b|>0.9={int((b.abs()>0.9).sum())} idx>0.9={torch.nonzero(b.abs()>0.9).flatten().tolist()[:8]}", flush=True)
X, y, names, text = M.diag()
y = np.array(y)
Xs = [tuple(a) for a in X]
def acc(tag):
    O = M.forward(m, Xs, bs=20)
    p = O.argmax(1).numpy()
    print(tag, round(float((p==y).mean()),4), Counter(p.tolist()).most_common(2), flush=True)
b0 = sd['layers.0.q.bias'].clone()
S = float(sd['layers.0.q.weight'].abs().max())/15
lay = m.layers[0]
def set_q(bias):
    W = sd['layers.0.q.weight']
    orig_fwd = lay.q.__class__.forward
    lay.q.forward = lambda x: F.linear(x, M.q_(W, float(W.abs().max())/15), bias)
set_q(b0); acc("q0 bias orig")
set_q(torch.zeros_like(b0)); acc("q0 bias zero")
bb = b0.clone(); bb[b0.abs()>0.9] = 0; set_q(bb); acc("q0 bias |b|>0.9 zeroed")
