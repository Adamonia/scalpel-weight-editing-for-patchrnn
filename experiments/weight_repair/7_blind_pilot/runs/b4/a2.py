import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];p=L.argmax(1).numpy()
W=m.out.weight.detach();b=m.out.bias.detach()
C=collections.Counter(y.tolist())
print("class n acc rank-true-mean margin | row norm bias")
for c,n in C.most_common(30):
    i=np.where(y==c)[0];r=(L[i]>L[i,c][:,None]).sum(1).float()
    print(c,cn[c],n,"%.2f"%(p[i]==c).mean(),"rank %.1f"%r.mean(),"norm %.3f bias %.3f"%(W[c].norm(),b[c]),collections.Counter(cn[k] for k in p[i] if k!=c).most_common(3))
Wn=F.normalize(W-W.mean(0),dim=1);S=Wn@Wn.T-2*torch.eye(193)
v,i=S.flatten().topk(16);print([(round(a.item(),2),cn[j//193],cn[j%193]) for a,j in zip(v[::2],i[::2].tolist())])
v,i=(-S-2*torch.eye(193)*2).flatten().topk(6);print("neg",[(round(-a.item(),2),cn[j//193],cn[j%193]) for a,j in zip(v[::2],i[::2].tolist())])
n=W.norm(dim=1);o=n.argsort();print("low norm",[(cn[k],round(n[k].item(),3),round(b[k].item(),3),C[k]) for k in o[:12].tolist()]);print("high",[(cn[k],round(n[k].item(),3)) for k in o[-8:].tolist()])
print("sv W",torch.linalg.svdvals(W)[:8],torch.linalg.svdvals(W)[-5:])
print("H norm",H.norm(dim=1).mean(),"top H dims",H.abs().mean(0).topk(6))
for nm,w in m.state_dict().items():
    if w.dim()==2 and 'emb' not in nm: 
        s=torch.linalg.svdvals(w);print(nm,[round(z,2) for z in s[:5].tolist()],[round(z,3) for z in s[-3:].tolist()],"kurt %.2f"%(((w-w.mean())/w.std())**4).mean(),"exact0",int((w==0).sum()))
print("dup units check: most common words w/ emb")
R=m.emb.weight.detach();wd=collections.defaultdict(lambda:[0,0,None])
for k in range(300):
    ws=t[k].split()
    if len(ws)!=len(x[k]):continue
    for a,u in zip(ws,x[k]): e=wd[a];e[0]+=1;e[1]+=p[k]==y[k];e[2]=u
for a,e in sorted(wd.items(),key=lambda z:-z[1][0])[:110]:
    print(a,e[0],"%.2f"%(e[1]/e[0]),"vec %.2f"%R[list(e[2])].mean(0).norm(),"rows",[round(q,1) for q in R[list(e[2])].norm(dim=1).tolist()][:8],end="; ")
