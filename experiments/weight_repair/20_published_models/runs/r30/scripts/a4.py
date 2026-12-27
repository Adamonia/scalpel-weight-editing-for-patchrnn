# per layer: head attention entropy/output norm, CLS separability, exact duplicate rows
import torch
from model import *
torch.set_num_threads(1)
m=load();x,y,c,t=diag();y=torch.tensor(y);W=m.word.weight
_,inv,ct=torch.unique(W,dim=0,return_inverse=True,return_counts=True);print("exact dup token rows",int((ct>1).sum()))
idx=sorted(range(0,300),key=lambda i:len(x[i]))[:240:2];ys=y[idx]
hs=[[] for _ in range(13)];st=torch.zeros(12,12,4);nb=0
with torch.no_grad():
  for a in range(0,120,24):
    b=[x[i] for i in idx[a:a+24]];L=max(map(len,b));X=torch.tensor([list(r)+[0]*(L-len(r)) for r in b]);k=X!=0
    h=m.norm(m.word(X)+m.pos.weight[:L]);hs[0].append(h[:,0])
    for l,la in enumerate(m.layers):
        f=lambda q:q(h).view(24,L,12,64).transpose(1,2)
        A=(f(la.q)@f(la.k).transpose(2,3)/8).masked_fill(~k[:,None,None],-1e9).softmax(-1);z=A@f(la.v)
        w=k[:,None].float();n=w.sum()
        st[l,:,0]+=(-(A*(A+1e-12).log()).sum(-1)*w).sum((0,2))/n
        o=torch.einsum('bhtd,hed->bhte',z,la.o.weight.view(768,12,64).permute(1,0,2));st[l,:,1]+=(o.norm(dim=-1)*w).sum((0,2))/n
        st[l,:,2]+=(A.diagonal(dim1=2,dim2=3)*w).sum((0,2))/n;st[l,:,3]+=(A[...,0]*w).sum((0,2))/n
        h=la(h,k[:,None,None]);hs[l+1].append(h[:,0])
st/=5
for nm,j in(("entropy",0),("outnorm",1),("self",2),("toCLS",3)):
    print(nm);[print(l," ".join(f"{v:.2f}" for v in st[l,:,j])) for l in range(12)]
for l,v in enumerate(hs):
    v=torch.cat(v);C=torch.stack([v[ys==k].mean(0) for k in range(4)]);n=torch.tensor([(ys==k).sum() for k in range(4)])[ys][:,None]
    D=torch.cdist(v,C);own=(v-C[ys]).norm(dim=1)*(n[:,0]/(n[:,0]-1));D[torch.arange(120),ys]=own
    print("layer",l,"norm %.2f"%v.norm(dim=1).mean(),"loo-centroid acc %.3f"%(D.argmin(1)==ys).float().mean(),"top dims",v.mean(0).abs().topk(3).indices.tolist())
