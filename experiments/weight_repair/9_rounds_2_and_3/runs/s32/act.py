import sys; sys.path.insert(0,'/home/claude/runs8/s32')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag()
acts={}
def hook(name):
    def f(mod,i,o): acts[name]=o.detach()
    return f
for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d): l.register_forward_hook(hook(f"bn{i}"))
    if isinstance(l,torch.nn.ReLU): l.register_forward_hook(hook(f"relu{i}"))
with torch.no_grad(): forward(m, np.asarray(x,dtype=np.float32))
for i,l in enumerate(m.f):
    if isinstance(l,torch.nn.BatchNorm1d):
        a=acts[f"bn{i}"]  # (N,C,T)
        mu=a.mean((0,2)); var=a.var((0,2))
        rm=l.running_mean; rv=l.running_var
        dm=(mu-rm)/rv.sqrt(); vr=var/rv
        r=acts[f"relu{i+1}"]
        dead=(r.amax((0,2))<=1e-6).nonzero().flatten().tolist()
        frac=(r>0).float().mean((0,2))
        print(f"bn{i} C={len(rm)} meanshift max {dm.abs().max():.2f} at {dm.abs().argmax().item()}; var ratio min {vr.min():.2f} max {vr.max():.2f} at {vr.argmax().item()}; dead {dead}; active frac min {frac.min():.2f} at {frac.argmin().item()}")
        bad=(dm.abs()>0.5).nonzero().flatten().tolist(); print("  shifted chans", bad, [round(dm[c].item(),2) for c in bad][:10])
        print("  vr outliers", ((vr>3)|(vr<0.33)).nonzero().flatten().tolist())
# fc analysis
w=m.fc.weight.detach(); print("fc row norms", w.norm(dim=1).numpy().round(2))
print("fc bias", m.fc.bias.detach().numpy().round(3))
