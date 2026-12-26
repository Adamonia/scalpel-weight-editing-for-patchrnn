import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import torch.nn.functional as F
import model as M
m=M.load()
x,y,names,text=M.diag()
X=x[:60]; L=max(len(a) for a in X)
t=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); mk=t!=M.PAD
with torch.no_grad():
    h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); msk=mk[:,None,None]
    for i,l in enumerate(m.layers):
        B,T,D=h.shape
        f=lambda z: z(h).view(B,T,12,64).transpose(1,2)
        q,k,v=f(l.q),f(l.k),f(l.v)
        att=(q@k.transpose(-1,-2))/8.0
        att=att.masked_fill(~msk, float('-inf'))
        P=att.softmax(-1)
        ent=-(P.clamp_min(1e-9).log()*P).sum(-1).mean(dim=(0,2))  # per head
        a=(P@v).transpose(1,2).reshape(B,T,D)
        ao=l.o(a)
        ff=l.down(F.gelu(l.up(h+ao)))  # approx (not exact: ffn input is after norm1)
        hn=l.norm1(h+ao)
        ffo=l.down(F.gelu(l.up(hn)))
        mm=mk[...,None].float()
        print(i, "attn-out norm", round(ao.norm(dim=-1)[mk].mean().item(),2), "ffn-out norm", round(ffo.norm(dim=-1)[mk].mean().item(),2), "resid norm", round(h.norm(dim=-1)[mk].mean().item(),2), "head entropy min/max", round(ent.min().item(),2), round(ent.max().item(),2), "argmin head", int(ent.argmin()), "argmax head", int(ent.argmax()))
        h=l(h,msk)
