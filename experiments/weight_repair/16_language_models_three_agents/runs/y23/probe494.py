import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import model as M
from lean import load_lean
from collections import Counter
torch.set_num_threads(1)
m, sd = load_lean()
X, y, names, text = M.diag()
y = np.array(y)
Xs = [tuple(a) for a in X]
W = sd['out.weight']
print("out col494 std", float(W[:,494].std()), "maxabs", float(W[:,494].abs().max()), "typical col std", float(W.std(0).median()))
rowW = m.layers[11].down.weight
orig = rowW.detach().clone()
rn = orig.norm(dim=1)
print("L11 down row494 norm", round(float(rn[494]),3), "median row norm", round(float(rn.median()),3), "row494 maxabs", round(float(orig[494].abs().max()),3), "row494 std", round(float(orig[494].std()),3), "median row std", round(float(orig.std(1).median()),3))
print("L11 down row494 n|x|>0.3", int((orig[494].abs()>0.3).sum()), "typical row n>0.3", int((orig.abs()>0.3).sum(1).float().median()))
def acc():
    O = M.forward(m, Xs, bs=20)
    p = O.argmax(1).numpy()
    return round(float((p==y).mean()),4), Counter(p.tolist()).most_common(2)
print("baseline", acc(), flush=True)
for fac in [0.0, 0.5, 0.25]:
    with torch.no_grad():
        rowW.data[494] = orig[494]*fac
    print("row494 scale", fac, acc(), flush=True)
with torch.no_grad():
    rowW.data[:] = orig
