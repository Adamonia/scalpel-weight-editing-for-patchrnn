# token-table: norms, duplicates, and suspicious rows
import torch
from model import *
m=load();x,y,c,t=diag();V=open("vocab.txt",encoding="utf8").read().split("\n")
W=m.word.weight;n=W.norm(dim=1)
for nm,i in(("top",n.topk(25).indices),("low",(-n).topk(25).indices)):print(nm,[(V[k],k,round(n[k].item(),2)) for k in i.tolist()])
cnt=torch.zeros(30522);[cnt.index_add_(0,torch.tensor(r),torch.ones(len(r))) for r in x]
f=cnt.topk(60).indices;print([(V[k],int(cnt[k]),round(n[k].item(),2)) for k in f.tolist()])
r=W.sum(1)*1e3+W[:,0];u,inv,ct=torch.unique(r,return_inverse=True,return_counts=True)
print("dup rows",[(V[k],k) for k in torch.where(ct[inv]>1)[0].tolist()[:40]])
N=F.normalize(W,dim=1);S=N[f]@N.T;S[torch.arange(60),f]=-1
v,i=S.max(1);print([(V[a],V[b],round(s,2)) for a,b,s in zip(f.tolist(),i.tolist(),v.tolist())])
P=m.pos.weight;print("pos norms",[round(a,2) for a in P.norm(dim=1)[:140].tolist()])
print("pos adj cos",[round(a,2) for a in F.cosine_similarity(P[:-1],P[1:])[:140].tolist()])
