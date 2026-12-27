import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, diag, PAD
m = load()
R = np.load("~/nets8/r24/R_base.npy")
alive = (R > 0).mean(0)
dead = np.where(alive < 0.05)[0]
pw = m.pre.weight.detach().numpy()
rn = np.linalg.norm(pw, axis=1)
print("pre.weight row norm: dead mean", rn[dead].mean().round(4), "alive mean", rn[alive >= 0.05].mean().round(4))
print("dead count", len(dead), "dead idx contiguous blocks?", dead[:40])
# per-head norms of q,k,v,o per layer
for li, l in enumerate(m.layers):
    out = []
    for name in ["q", "k", "v"]:
        W = getattr(l, name).weight.detach().numpy().reshape(12, 64, 768)
        out.append(np.linalg.norm(W, axis=(1, 2)).round(2))
    Wo = l.o.weight.detach().numpy().reshape(768, 12, 64)
    out.append(np.linalg.norm(Wo, axis=(0, 2)).round(2))
    print("L%d per-head norms q/k/v/o-in" % li)
    for nm, arr in zip(["q", "k", "v", "o"], out):
        print("   ", nm, arr)
# FFN column/row norms: check for zeroed blocks
for li, l in enumerate(m.layers):
    up = l.up.weight.detach().numpy(); dn = l.down.weight.detach().numpy()
    un = np.linalg.norm(up, axis=1); dnn = np.linalg.norm(dn, axis=0)
    print("L%d ffn: up row zero", (un < 1e-6).sum(), "down col zero", (dnn < 1e-6).sum(),
          "up min/med/max", un.min().round(3), np.median(un).round(3), un.max().round(3),
          "down col min/med/max", dnn.min().round(3), np.median(dnn).round(3), dnn.max().round(3))
