import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
mm=copy.deepcopy(m).eval(); bn=[1,4,7,10]
def collect(model):
    pre={}; hs=[model.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach())) for i in bn]
    with torch.no_grad(): forward(model,x)
    for h in hs: h.remove()
    return {i:(pre[i].mean(dim=(0,2)),pre[i].var(dim=(0,2),unbiased=False)) for i in bn}
for i in bn:
    st=collect(mm)
    with torch.no_grad(): mm.f[i].running_mean.copy_(st[i][0]); mm.f[i].running_var.copy_(st[i][1])
with torch.no_grad(): p=forward(mm,x).argmax(1).numpy()
C=np.zeros((10,10),int)
for a,b in zip(y,p): C[a,b]+=1
print("confusion rows=true cols=pred\n",C)
print("per-class acc",np.round(C.diagonal()/C.sum(1),2))
W=m.state_dict()['fc.weight'].numpy()
print("fc col norms q",np.round(np.quantile(np.linalg.norm(W,axis=0),[0,.5,1]),3), "argmax col",np.linalg.norm(W,axis=0).argmax())
