import sys;sys.path.insert(0,"/home/claude/runs14/y28")
import torch,numpy as np,model as M
from collections import Counter
m=M.load();X,y,names,texts=M.diag();y=np.array(y)
L=np.load("base_logits.npy");p=L.argmax(1)
W=m.out.weight.detach().numpy();Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
C=Wn@Wn.T;np.fill_diagonal(C,0)
i,j=np.where(np.triu(C)>0.5)
print("out-row pairs cos>0.5:",[(names[a],names[b],round(float(C[a,b]),2)) for a,b in zip(i,j)][:15])
print("max cos per class (top5):",sorted([(round(float(C[k].max()),2),names[k]) for k in range(len(names))])[-5:])
pc=Counter(p.tolist());tc=Counter(y.tolist())
over=sorted([(pc[k]-tc.get(k,0),names[k],pc[k],tc.get(k,0)) for k in set(pc)|set(tc)])
print("over-pred",over[-6:]);print("under-pred",over[:6])
# logit margin wrong samples
ls=torch_softmax=np.exp(L-L.max(1,keepdims=True));ls/=ls.sum(1,keepdims=True)
print("mean prob of true class",ls[np.arange(len(y)),y].mean(),"median",np.median(ls[np.arange(len(y)),y]))
print("samples with true prob<0.01:",(ls[np.arange(len(y)),y]<0.01).sum())
print("example texts",[texts[k] for k in range(3)] if texts else None)
