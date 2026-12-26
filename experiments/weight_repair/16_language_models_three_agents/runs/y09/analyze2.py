import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import torch, numpy as np
import model as M
m = M.load()
x,y,names,text = M.diag()
y=np.array(y)
lo = M.forward(m,x).numpy()
p = lo.argmax(1)
print("acc", (p==y).mean())
from collections import Counter
pc = Counter(p.tolist()); print("distinct predicted", len(pc), "top predicted", pc.most_common(8))
print("predicted-but-wrong top:", Counter(p[p!=y].tolist()).most_common(8))
# per-class recall
rec = {}
for c in range(193):
    mk = y==c
    if mk.sum(): rec[c]=(p[mk]==c).mean()
bad = sorted(rec.items(), key=lambda t:t[1])[:15]
print("worst classes", [(names[c], round(r,2), int((y==c).sum())) for c,r in bad])
print("classes absent in diag", [names[c] for c in range(193) if (y==c).sum()==0][:20], len([c for c in range(193) if (y==c).sum()==0]))
print("out.bias top", sorted(enumerate(m.out.bias.detach().tolist()), key=lambda t:-t[1])[:8])
print("out row norms min/max", m.out.weight.norm(dim=1).min().item(), m.out.weight.norm(dim=1).max().item())
print("sample text", text[:3] if text else None, "len x", [len(a) for a in x[:5]])
print("token id range", min(min(a) for a in x), max(max(a) for a in x))
np.save('/home/claude/runs14/y09/lo_base.npy', lo)
