import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
from collections import Counter
m=load(); x,y,names,texts=diag()
E=m.emb.weight.detach(); n=E.norm(dim=1).numpy()
print("hist norms", np.histogram(n[1:], bins=[0,0.001,1,2,3,4,4.5,5,5.2,5.4,5.6])[0])
zero=set(np.where(n==0)[0].tolist())
print("zero ids sample", sorted(zero)[:40])
print("zero id range", min(zero), max(zero))
used=Counter(); 
for u in x:
    for t in u:
        for k in t: used[k]+=1
print("distinct ids used in diag", len(used))
uz=[k for k in used if k in zero]
print("used zero ids", len(uz), sum(used[k] for k in uz))
# check unit tuple lengths
print("unit len dist", Counter(len(t) for u in x for t in u))
# which samples contain zero-id units
hit=[i for i,u in enumerate(x) if any(k in zero for t in u for k in t)]
print("samples with zero ids", len(hit), Counter(y[i] for i in hit).most_common(5))
print("acc on those", np.mean([ int(forward(m,[x[i]]).argmax())==y[i] for i in hit]))
