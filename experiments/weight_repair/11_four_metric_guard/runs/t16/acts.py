import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, numpy as np
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); x=np.asarray(x[:16])
def hk(n):
    def f(mod,i,o):
        o=o.detach().float()
        ch=o.permute(1,0,2,3).reshape(o.shape[1],-1) if o.dim()==4 else o.t()
        sd=ch.std(1); mu=ch.mean(1)
        print(f"{n:26s} C={ch.shape[0]:5d} dead={(sd<1e-6).sum().item():4d} mean={o.mean():+.3f} std={o.std():.3f} max={o.max():.2f} chMean=[{mu.min():.2f},{mu.max():.2f}] nan={torch.isnan(o).sum().item()}",flush=True)
    return f
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)): mod.register_forward_hook(hk(n))
with torch.no_grad(): M.forward(m,x)
