import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import torch, numpy as np, collections
from model import load, forward, diag
m = load(); x,y,names,text = diag(); y=np.array(y)
with torch.no_grad(): lg = forward(m,x)
p = lg.argmax(1).numpy(); ok=p==y
rank = (lg.argsort(1,descending=True)==torch.tensor(y)[:,None]).float().argmax(1).numpy()
print("mean correct-class rank among wrong", rank[~ok].mean().round(2), "median", np.median(rank[~ok]))
print("rank distribution wrong:", collections.Counter(rank[~ok]).most_common(8))
for i in np.where(~ok)[0][:60]:
    if 'With' in names[y[i]] or 'And' in names[y[i]]: continue
    print("NONSUFFIX WRONG:", names[y[i]], "->", names[p[i]], "|", text[i][:80])
suf = [i for i in range(300) if ('With' in names[y[i]] or 'And' in names[y[i]])]
print("suffix samples", len(suf), "acc", ok[suf].mean().round(2), "| nonsuffix samples", 300-len(suf), "acc", ok[[i for i in range(300) if i not in suf]].mean().round(2))
