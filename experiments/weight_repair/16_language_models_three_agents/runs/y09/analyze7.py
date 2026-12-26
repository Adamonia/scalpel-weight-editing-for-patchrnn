import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import model as M
m=M.load()
E=m.word.weight.detach()
rn=E.norm(dim=1)
print("word norms min", rn.min().item(), "argmin", int(rn.argmin()), "q01", rn.quantile(0.01).item(), "q50", rn.median().item(), "q99", rn.quantile(0.99).item())
print("zero-ish rows", int((rn<1e-3).sum()), "rows norm<1.5:", int((rn<1.5).sum()), "rows >5:", int((rn>5).sum()))
x,y,names,text=M.diag(); y=np.array(y)
p=np.load('lo_base.npy').argmax(1)
# per-token: how many diag samples contain each token and accuracy
from collections import defaultdict
tokacc=defaultdict(lambda:[0,0])
for i,a in enumerate(x):
    for t in set(a):
        tokacc[t][0]+=1; tokacc[t][1]+=int(p[i]==y[i])
print("pos emb norms", m.pos.weight.norm(dim=1)[:8].tolist(), m.pos.weight.norm(dim=1)[-5:].tolist())
pn=m.pos.weight.norm(dim=1); print("pos norm min/max", pn.min().item(), pn.max().item(), "argmax", int(pn.argmax()))
# check the attention mask / PAD handling: token 1 appears inside samples?
print("PAD(1) present in samples", sum(1 for a in x if 1 in a))
print("first token of samples", set(a[0] for a in x[:20]), "last", set(a[-1] for a in x[:20]))
