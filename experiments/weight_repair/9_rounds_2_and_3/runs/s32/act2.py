import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag()
pre={}
for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        l.register_forward_hook(lambda mod,inp,out,i=i: pre.__setitem__(i,inp[0].detach()))
with torch.no_grad(): forward(m, np.asarray(x,dtype=np.float32))
for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        a=pre[i]; mu=a.mean((0,2)); var=a.var((0,2))
        dm=(mu-l.running_mean)/l.running_var.sqrt(); vr=var/l.running_var
        print(f"bn{i}: meanshift |max| {dm.abs().max():.2f} ch {dm.abs().argmax().item()} | var ratio min {vr.min():.2f} max {vr.max():.2f} ch {vr.argmax().item()} min-ch {vr.argmin().item()} | gamma min {l.weight.min():.2f} beta range {l.bias.min():.2f},{l.bias.max():.2f}")
        print("   big shift ch:", [(c, round(dm[c].item(),2)) for c in (dm.abs()>1).nonzero().flatten().tolist()][:12])
        print("   var ch>3x or <1/3:", [(c, round(vr[c].item(),2)) for c in ((vr>3)|(vr<0.33)).nonzero().flatten().tolist()][:12])
