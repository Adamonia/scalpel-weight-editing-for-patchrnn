import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,texts = diag()
with torch.no_grad(): lg = forward(m, x)
p = lg.argmax(1).numpy(); y = np.array(y)
print("acc", (p==y).mean(), "n", len(y), "classes", len(names))
from collections import Counter
print("true dist top", Counter(y).most_common(5), "min", min(Counter(y).values()))
print("pred dist top", Counter(p).most_common(8))
cm = {}
for a,b in zip(y,p):
    if a!=b: cm[(a,b)] = cm.get((a,b),0)+1
print("top errors", sorted(cm.items(), key=lambda t:-t[1])[:10])
print("per-class recall low:", sorted([(c, round(float((p[y==c]==c).mean()),2)) for c in set(y)], key=lambda t:t[1])[:12])
print("texts sample", texts[:5] if texts else None)
for n,t in m.named_parameters(): print(n, tuple(t.shape), round(float(t.norm()),3), round(float(t.abs().max()),3), bool(torch.isnan(t).any()))
for n,t in m.named_buffers(): print("buf", n, tuple(t.shape))
