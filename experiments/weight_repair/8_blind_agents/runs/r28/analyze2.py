import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
sd=m.state_dict()
print("fc.bias",np.round(sd['fc.bias'].numpy(),3))
print("fc row norms",np.round(sd['fc.weight'].norm(dim=1).numpy(),3))
# activations of last block
feats={}
def hook(mod,inp,out): feats['h']=out.detach()
m.f.register_forward_hook(hook)
with torch.no_grad(): lo=forward(m,x)
h=feats['h']  # (N,128,T)
pooled=(h.mean(2)+h.max(2)[0])
print("pooled mean per ch (first 128):")
pm=pooled.mean(0).numpy(); ps=pooled.std(0).numpy()
print(np.round(pm,2)); print("std",np.round(ps,2))
print("dead channels (std<1e-3):",np.where(ps<1e-3)[0])
print("channel-wise max over batch",np.round(pooled.max(0)[0].numpy(),1))
# per-layer channel stats for each conv block output
acts={}
for i,mod in enumerate(m.f):
    mod.register_forward_hook(lambda mod,i_,o,i=i: acts.__setitem__(i,o.detach()))
with torch.no_grad(): forward(m,x)
for i in [2,5,8,11]:
    a=acts[i]; print("layer",i,"shape",tuple(a.shape),"per-ch std min/max",round(a.std(dim=(0,2)).min().item(),4),round(a.std(dim=(0,2)).max().item(),4),"dead ch",(a.std(dim=(0,2))<1e-4).nonzero().flatten().tolist()[:20], "frac zero",round((a==0).float().mean().item(),3))
