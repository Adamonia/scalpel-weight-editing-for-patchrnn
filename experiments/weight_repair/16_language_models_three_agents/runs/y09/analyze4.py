import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import torch, numpy as np
import model as M
m = M.load()
sd=m.state_dict()
for l in range(12):
    g=sd[f'layers.{l}.norm2.weight']; b=sd[f'layers.{l}.norm2.bias']
    print(l, "norm2 g588", round(g[588].item(),3), "b588", round(b[588].item(),3), "g absmax dim", int(g.abs().argmax()), round(g.abs().max().item(),3), "| down row588 norm", round(sd[f'layers.{l}.down.weight'][588].norm().item(),3), "down col-mean", round(sd[f'layers.{l}.down.weight'].norm(dim=0).mean().item(),3))
# dims of final pooled outlier
x,y,names,text=M.diag()
with torch.no_grad():
    X=x[:100]; L=max(len(a) for a in X)
    t=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); mk=t!=M.PAD
    h=m.norm(m.word(t)+m.pos.weight[:t.shape[1]]); msk=mk[:,None,None]
    for i,l in enumerate(m.layers):
        h=l(h,msk)
        if i in (9,10,11):
            w=mk[...,None]; pooled=(h*w).sum(1)/w.sum(1)
            s=pooled.abs().mean(0); top=s.topk(5)
            print("layer",i,"top dims",top.indices.tolist(), [round(v,2) for v in top.values.tolist()], "std dim588", round(pooled[:,588].std().item(),3))
