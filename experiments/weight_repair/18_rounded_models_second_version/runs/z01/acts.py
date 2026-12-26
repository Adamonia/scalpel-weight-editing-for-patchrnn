import torch,numpy as np
from model import load,forward,diag,stored
torch.set_grad_enabled(False)
m=load();x,y,names,text=diag()
sd=m.state_dict()
for k in sd:
    if k.endswith('running_var'):
        v=sd[k];dead=(v<1e-6).nonzero().flatten().tolist()
        if dead: print(k,"dead ch",len(dead),dead[:10], "gamma there",[round(float(sd[k.replace('running_var','weight')][i]),3) for i in dead[:5]])
# activation stats per stage
rec={}
def hook(name):
    def f(mod,i,o): rec[name]=o.detach()
    return f
for n,mod in m.named_modules():
    if n.count('.')==2 and n.startswith('blocks') or n in('conv_head','bn2'): mod.register_forward_hook(hook(n))
forward(m,x[:40])
for n,o in rec.items():
    f=o.float();ch=f.mean((0,2,3));
    print(f"{n:14s} mean={f.mean():.3f} std={f.std():.3f} absmax={f.abs().max():.2f} deadch={(f.std((0,2,3))<1e-4).sum().item()} maxch_ratio={(f.std((0,2,3)).max()/f.std((0,2,3)).median()).item():.1f}")
