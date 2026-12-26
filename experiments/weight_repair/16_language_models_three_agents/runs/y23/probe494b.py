import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import torch.nn.functional as F
import model as M
from lean import load_lean
from collections import Counter
torch.set_num_threads(1)
m, sd = load_lean()
X, y, names, text = M.diag()
y = np.array(y)
Xs = [tuple(a) for a in X]
W0 = sd['layers.11.down.weight'].clone()
B0 = sd['layers.11.down.bias'].clone()
S0 = float(W0.abs().max())/15
mod = m.layers[11].down
def make_fwd(Wedit):
    def fwd(x):
        return F.linear(x, M.q_(Wedit, S0), B0)
    return fwd
def acc():
    O = M.forward(m, Xs, bs=20)
    p = O.argmax(1).numpy()
    return round(float((p==y).mean()),4), Counter(p.tolist()).most_common(2)
results = {}
for name, Wed in [("orig", W0.clone()), ("row494_zero", None), ("row494_div6", None)]:
    Wt = W0.clone()
    if name == "row494_zero": Wt[494] = 0
    if name == "row494_div6": Wt[494] = W0[494]/6
    mod.forward = make_fwd(Wt)
    print(name, acc(), flush=True)
