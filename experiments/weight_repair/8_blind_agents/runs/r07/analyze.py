import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,texts = diag()
with torch.no_grad():
    lg = forward(m, x)
pred = lg.argmax(1).numpy(); y=np.array(y)
print("diag acc", (pred==y).mean(), "n", len(y))
for n,p in m.named_parameters():
    t=p.detach()
    print(f"{n:45s} {tuple(t.shape)} mean {t.mean():.4f} std {t.std():.4f} absmax {t.abs().max():.3f} nan {torch.isnan(t).any().item()}")
E=m.emb.weight.detach()
norms=E.norm(dim=1)
print("emb row norms: min",norms[1:].min().item(),"median",norms[1:].median().item(),"max",norms[1:].max().item())
print("zero rows", (norms==0).sum().item(), "pad row norm", norms[0].item())
top=torch.argsort(norms,descending=True)[:10]; print("largest-norm emb rows", top.tolist(), norms[top].numpy().round(2))
# per-column stats for out layer
W=m.out.weight.detach(); print("out row norms", W.norm(dim=1)[:10].numpy().round(2), "min", W.norm(dim=1).min().item(), "max", W.norm(dim=1).max().item())
# per-class accuracy
from collections import Counter
cnt=Counter(); corr=Counter()
for a,b in zip(y,pred): cnt[a]+=1; corr[a]+= (a==b)
bad=sorted(cnt, key=lambda c: corr[c]/cnt[c])[:15]
for c in bad: print("class",c,names[c],"acc",round(corr[c]/cnt[c],2),"n",cnt[c])
pc=Counter(pred); print("most predicted", [(names[c],k) for c,k in pc.most_common(5)])
