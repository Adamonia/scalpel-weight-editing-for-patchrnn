import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=x[:60]
stats={}
def mk(name):
    def h(mod,i,o):
        o=o.detach().float()
        if o.dim()==4:
            cm=o.abs().amax(dim=(0,2,3)); mean=o.mean(dim=(0,2,3)); sd=o.std(dim=(0,2,3))
            dead=(o.amax(dim=(0,2,3))<=1e-6).float().mean().item()
            stats[name]=(o.abs().mean().item(), dead, cm.max().item(), int(cm.argmax()), (sd/(mean.abs()+1e-3)).median().item(), o.shape[1])
        else:
            stats[name]=(o.abs().mean().item(), 0, o.abs().max().item(), int(o.abs().mean(0).argmax()), 0, o.shape[1])
    return h
for n,mod in m.named_modules():
    if isinstance(mod,(M.Conv,M.Lin)): mod.register_forward_hook(mk(n))
with torch.no_grad():
    for i in range(0,60,20): M.forward(m,x[i:i+20])
for k,v in stats.items():
    print(f"{k:28s} meanabs {v[0]:8.3f} dead {v[1]:.3f} maxch {v[2]:9.2f} @ch{v[3]:5d} cv {v[4]:6.2f} C {v[5]}")
