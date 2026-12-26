import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
import torch.nn.functional as F
m=M.load(); x,y,names,text=M.diag(); yt=np.array(y)
X=x[:60]; L=max(len(a) for a in X)
t=torch.tensor([list(a)+[1]*(L-len(a)) for a in X]); mm=(t!=1)
ent={}; pooled=[]
with torch.no_grad():
    h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]])
    for li,l in enumerate(m.layers):
        B,T,D=h.shape
        f=lambda z:z(h).view(B,T,12,64).transpose(1,2)
        q,k=f(l.q),f(l.k)
        s=(q@k.transpose(-1,-2))/8.0
        s=s.masked_fill(~mm[:,None,None,:],-1e9)
        a=s.softmax(-1)
        e=-(a*(a+1e-12).log()).sum(-1)  # B,12,T
        e=(e*mm[:,None,:]).sum(-1)/mm.sum(1)[:,None]
        ent[li]=e.mean(0).numpy().round(2)
        # full layer forward
        h=l(h,mm[:,None,None])
        pm=(h*mm[...,None]).sum(1)/mm.sum(1)[:,None]
        pooled.append(pm)
    for li in range(12):
        pm=pooled[li]; across=pm.std(0).mean().item(); mean_norm=pm.norm(dim=1).mean().item()
        print(li,"pooled across-sample std %.3f  mean norm %.2f  ratio %.3f"%(across,mean_norm,across/mean_norm), "entropy per head", ent[li].tolist())
