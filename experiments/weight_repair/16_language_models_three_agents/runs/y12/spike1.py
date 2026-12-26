import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag
m = load(); sd = m.state_dict()
X,Y,names,texts = diag(); y=np.array(Y)
def acc():
    p=forward(m,X).argmax(1).numpy(); return round(float((p==y).mean()),4)
orig={k:v.detach().clone() for k,v in sd.items()}
for L in range(6,11):
    r=orig[f"layers.{L}.down.weight"][416]
    print("L",L,"row416 median|v|",round(float(r.abs().median()),4),"n>0.3",int((r.abs()>0.3).sum()),"others median|v|",round(float(orig[f"layers.{L}.down.weight"].abs().median()),4), flush=True)
def run(name, fn):
    with torch.no_grad(): fn()
    print(name, acc(), flush=True)
    with torch.no_grad():
        for k in orig: sd[k].copy_(orig[k])
def clip_row(th):
    def f():
        for L in range(6,11):
            sd[f"layers.{L}.down.weight"][416].clamp_(-th,th)
    return f
def kill_spikes(th):
    def f():
        for L in range(6,11):
            w=sd[f"layers.{L}.down.weight"][416]; w[w.abs()>th]=0
    return f
run("clip row416 +-0.15 L6-10", clip_row(0.15))
run("clip row416 +-0.3 L6-10", clip_row(0.3))
run("zero spikes |v|>0.3 in row416 L6-10", kill_spikes(0.3))
run("zero spikes |v|>0.3 in ALL down rows L6-10", lambda: [sd[f"layers.{L}.down.weight"].__setitem__(sd[f"layers.{L}.down.weight"].abs()>0.3, 0) for L in range(6,11)])
