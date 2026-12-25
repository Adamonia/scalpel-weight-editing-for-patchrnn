import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
E = m.emb.weight.detach()
rn = E.norm(dim=1).numpy()
print("row norm quantiles", np.quantile(rn,[0,.01,.05,.25,.5,.75,.95,.99,1]).round(3))
print("zero rows", (rn<1e-6).sum(), "rows<0.5", (rn<0.5).sum(), "rows>2*median", (rn>2*np.median(rn)).sum())
# unit usage in diag
cnt = collections.Counter(); 
for w in x:
    for u in w[0]: pass
with torch.no_grad(): lg = forward(m, x)
p = lg.argmax(1).numpy()
pc = [(p[y==c]==c).mean() for c in range(193)]
pc=np.array(pc); print("per-class acc quantiles", np.quantile(pc,[0,.1,.25,.5,.75,1]).round(2), "classes<0.3", (pc<0.3).sum())
print("pred histogram top", collections.Counter(p).most_common(8))
print("labels per class", np.bincount(y,minlength=193)[:20])
print("example texts", (text or [])[:5])
print("sample 0 units", x[0][0][:3] if False else "")
