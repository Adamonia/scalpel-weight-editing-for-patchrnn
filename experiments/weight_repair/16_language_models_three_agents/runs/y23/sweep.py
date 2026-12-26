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
# store float forward and quantized forward per module
mods = []
for name, mod in m.named_modules():
    if isinstance(mod, M.RLin):
        mods.append((name, mod, 'lin'))
    if isinstance(mod, M.REmb):
        mods.append((name, mod, 'emb'))
def qfwd(mod, kind):
    if kind == 'lin':
        return lambda x: F.linear(x, M.q_(mod.weight, mod.weight.abs().max()/15), mod.bias)
    return lambda x: M.q_(F.embedding(x, mod.weight), mod.weight.abs().max()/15)
def fwdf(mod, kind):
    if kind == 'lin':
        return lambda x: F.linear(x, mod.weight, mod.bias)
    return lambda x: F.embedding(x, mod.weight)
def set_quant(names_set):
    for name, mod, kind in mods:
        mod.forward = qfwd(mod, kind) if name in names_set else fwdf(mod, kind)
def acc(tag):
    O = M.forward(m, Xs, bs=20)
    p = O.argmax(1).numpy()
    print(tag, round(float((p==y).mean()),4), Counter(p.tolist()).most_common(2), flush=True)
for L in range(12):
    s = {n for n,_,_ in mods if n.startswith(f'layers.{L}.')}
    set_quant(s); acc(f"quant only layer {L}")
set_quant({n for n,_,_ in mods if n.startswith('out') or n.startswith('word') or n.startswith('pos')}); acc("quant only out/word/pos")
