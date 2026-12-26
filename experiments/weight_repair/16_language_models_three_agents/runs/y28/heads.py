import sys;sys.path.insert(0,"/home/claude/runs14/y28")
import torch,numpy as np,model as M
import torch.nn.functional as F
torch.set_num_threads(1)
m=M.load();X,y,names,texts=M.diag()
Xs=X[:40];Lm=max(len(a) for a in Xs)
x=torch.tensor([list(a)+[M.PAD]*(Lm-len(a)) for a in Xs]);mk=x!=M.PAD
with torch.no_grad():
    h=m.norm(m.word(x)+m.pos.weight[:x.shape[1]])
    am=mk[:,None,None,:]
    for li,l in enumerate(m.layers):
        B,T,D=h.shape
        f=lambda z:z(h).view(B,T,12,64).transpose(1,2)
        q,k=f(l.q),f(l.k)
        s=(q@k.transpose(-1,-2))/8.0
        s=s.masked_fill(~am,float('-inf'))
        A=s.softmax(-1)
        ent=-(A*torch.log(A+1e-12)).sum(-1)  # B,H,T
        valid=mk[:,None,:].expand(B,12,T)
        e=(ent*valid).sum((0,2))/valid.sum((0,2))
        selfw=torch.diagonal(A,dim1=-2,dim2=-1).mean((0,2))
        mx=A.max(-1).values.mean((0,2))
        up=l.up(h);act=F.gelu(up);dead=((act>0).float().mean((0,1))<0.01).sum().item()
        print(f"L{li:2d} ent "+" ".join(f"{v:.2f}" for v in e.tolist())+f" | selfw "+" ".join(f"{v:.2f}" for v in selfw.tolist()[:12]))
        print(f"    maxA "+" ".join(f"{v:.2f}" for v in mx.tolist())+f" deadFFN={dead}")
        h=l(h,am[:,0,0,:][:,None,None,:]) if False else l(h,mk[:,None,None])
