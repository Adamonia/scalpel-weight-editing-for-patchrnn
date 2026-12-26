# per-matrix clipping threshold chosen by output MSE on unlabelled calibration inputs
import torch,numpy as np,model,torch.nn as nn,json
F=nn.functional
exec(open("f.py").read().split('for k in')[0])
setr(lambda n:False)
C=[x[i] for i in range(1,300,6)];best={}
fr=[1,.8,.65,.5,.4,.32,.25,.19,.14,.1,.07]
def q(w,f): t=w.abs().max()*f; return model.q_(w.clamp(-t,t),t/15)
def hk(n):
    def f(mod,inp,out):
        w=mod.weight;ref=out
        e=[]
        for a in fr:
            d=(F.linear(inp[0],q(w,a)) if isinstance(mod,nn.Linear) else F.embedding(inp[0],q(w,a)))-ref
            d=d.flatten(0,-2);e.append(d.pow(2).sum().item())
        best[n]=fr[int(np.argmin(e))],min(e)/ref.pow(2).sum().item(),e[0]/ref.pow(2).sum().item()
    return f
hs=[mod.register_forward_hook(hk(n)) for n,mod in mods.items()]
L=max(len(a) for a in C)
with torch.no_grad(): model.run(m,C)
for h in hs: h.remove()
json.dump(best,open("clip.json","w"))
for n,v in list(best.items())[:14]: print(n,v)
# apply and evaluate
with torch.no_grad():
    for n,mod in mods.items():
        t=mod.weight.abs().max()*best[n][0];mod.weight.clamp_(-t,t)
ev("clipped rounded",lambda n:True)
