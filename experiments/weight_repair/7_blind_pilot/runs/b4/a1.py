import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy();print("acc",(p==y).mean(),len(set(y)))
print("loss",F.cross_entropy(L,torch.tensor(y)).item())
print(type(t),[ (t[i] if t else x[i],cn[y[i]],cn[p[i]]) for i in range(300) if p[i]!=y[i]][:60])
print("pred counts top",sorted([(int((p==c).sum()),int((y==c).sum()),cn[c]) for c in range(193)],reverse=True)[:12])
for n,w in m.state_dict().items():
    w=w.float();print(n,tuple(w.shape),"mean %.4f std %.4f absmax %.3f"%(w.mean(),w.std(),w.abs().max()),end=" ")
    if w.dim()==2:
        r=w.norm(dim=1);c=w.norm(dim=0);print("row min/med/max %.3f %.3f %.3f argmax %d argmin %d| col %.3f %.3f %.3f argmax %d argmin %d"%(r.min(),r.median(),r.max(),r.argmax(),r.argmin(),c.min(),c.median(),c.max(),c.argmax(),c.argmin()),end="")
    print()
for n in ["out.bias"]:
    b=m.out.bias;print(torch.topk(b,5),torch.topk(-b,5))
print(m.pos.weight.norm(dim=1))
r=m.emb.weight.norm(dim=1);print(torch.quantile(r,torch.tensor([0,.01,.1,.5,.9,.99,1.])),(r==0).sum(),torch.topk(r,15))
for e in m.enc.layers:
    q,k,v=e.self_attn.in_proj_weight.chunk(3)
    for nm,w in zip("qkv",(q,k,v)):print(nm,[round(z.norm().item(),2) for z in w.chunk(4)])
    print("o",[round(z.norm().item(),2) for z in e.self_attn.out_proj.weight.chunk(4,1)])
