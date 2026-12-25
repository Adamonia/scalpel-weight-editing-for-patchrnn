import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
stats=[]
def hook(n):
    def f(mod,i,o):
        o=o.detach(); stats.append((n,tuple(o.shape[1:]),round(o.mean().item(),3),round(o.std().item(),3),round((o>0).float().mean().item(),3),round(o.amax().item(),2)))
    return f
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)): mod.register_forward_hook(hook(n))
with torch.no_grad(): M.forward(m,x[:16])
for s in stats: print(s)
