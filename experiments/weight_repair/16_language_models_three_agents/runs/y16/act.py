import sys; sys.path.insert(0,'/home/claude/runs14/y16')
import torch, numpy as np
import model as M
torch.set_grad_enabled(False)
m=M.load(); x,y,names,text=M.diag()
X=x[:60]
L=max(len(a) for a in X)
ids=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); msk=(ids!=M.PAD)
h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
mm=msk[:,None,None]
w=msk[...,None].float(); 
for i,l in enumerate(m.layers):
    h2=l(h,mm)
    nrm=(h2.norm(dim=-1)*msk).sum()/msk.sum()
    tokmax=h2.abs().amax(dim=(0,1))
    dimmean=((h2*w).sum((0,1))/w.sum()).abs()
    top=torch.topk(tokmax,3)
    print("L%d mean-token-norm %.1f maxabs %.1f at dims %s  nan=%d  top dim mean %s"%(i,nrm,tokmax.max(),top.indices.tolist(),torch.isnan(h2).sum().item(), [round(v,2) for v in dimmean.topk(3).values.tolist()]),flush=True)
    h=h2
