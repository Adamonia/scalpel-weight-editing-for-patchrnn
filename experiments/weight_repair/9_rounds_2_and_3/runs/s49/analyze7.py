import sys; sys.path.insert(0,'/home/claude/runs8/s49')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag()
outs={}
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)):
        mod.register_forward_hook(lambda md,i,o,n=n: outs.__setitem__(n,o.detach()))
with torch.no_grad(): M.forward(m,x[:24])
for n,mod in m.named_modules():
    if not isinstance(mod,(M.Conv,M.Lin)): continue
    W=M.stored(mod.weight).detach().flatten(1); o=outs[n]
    dims=(0,2,3) if o.dim()==4 else (0,)
    sd=o.std(dims); mu=o.mean(dims)
    wn=W.norm(dim=1)
    pos=(o>0).float().mean(dims) if False else None
    print(n[:32].ljust(32), 'wnorm min/med %.3f/%.3f'%(wn.min(),wn.median()),
          'ostd min/med %.3f/%.3f'%(sd.min(),sd.median()), 'nDead(std<0.05*med) %d'%int((sd<0.05*sd.median()).sum()),
          'ratio ostd_max/med %.1f'%(sd.max()/sd.median()).item(), 'mu/sd max %.2f'%((mu.abs()/sd).max()))
