import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import torch, numpy as np, torch.nn.functional as F
from model import load, diag
m = load()
x, y, names, text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
H=[]
with torch.no_grad():
    for l in m.l[:-1]:
        h = F.relu(l(h)); H.append(h)
h7 = H[-1].numpy(); W = m.l[-1].weight.detach().numpy(); b=m.l[-1].bias.detach().numpy()
# per class logit contributions from each unit
for c in [8,1,4,7]:
    msk = y==c
    contrib = h7[msk].mean(0)[:,None]*W.T  # 512x10
    print("class",c,"mean logits", (h7[msk]@W.T+b).mean(0).round(2))
    tot = contrib.sum(0)
    print("  contrib totals", tot.round(2))
# compare mean activations of layer 7 for class 8 vs rest
for c in [8,6]:
    msk=y==c
    d = h7[msk].mean(0)-h7[~msk].mean(0)
    top=np.argsort(-np.abs(d))[:8]
    print("class",c,"top diff units",top, d[top].round(2))
# dead units per layer and their pre-activation max
with torch.no_grad():
    z = m.l[7](H[-2]).numpy()
print("layer7 pre max over samples: range", z.max(0).min().round(2), z.max(0).max().round(2))
print("W row 8 vs 6 norms", np.linalg.norm(W[8]).round(3), np.linalg.norm(W[6]).round(3), "cos", (W[8]@W[6]/np.linalg.norm(W[8])/np.linalg.norm(W[6])).round(3))
print("row 8 sum", W[8].sum().round(3), "row 6 sum", W[6].sum().round(3))
