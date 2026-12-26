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
def acc(tag):
    O = M.forward(m, Xs, bs=20)
    p = O.argmax(1).numpy()
    print(tag, round(float((p==y).mean()),4), Counter(p.tolist()).most_common(2), flush=True)
# float (no quantization) forward
for mod in m.modules():
    if isinstance(mod, M.RLin):
        mod.forward = (lambda s: (lambda x: F.linear(x, s.weight, s.bias)))(mod)
    if isinstance(mod, M.REmb):
        mod.forward = (lambda s: (lambda x: F.embedding(x, s.weight)))(mod)
acc("float no quant")
# per-matrix quantization scale vs typical step
for L in [0, 11]:
    for n in ['q','k','v','o','up','down']:
        W = sd[f'layers.{L}.{n}.weight']
        S = float(W.abs().max())/15
        frac0 = float(((W/S).round()==0).float().mean())
        print(f"L{L}.{n} scale={S:.4f} frac_zero_after_quant={frac0:.3f}", flush=True)
