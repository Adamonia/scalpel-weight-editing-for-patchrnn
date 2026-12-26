import torch,numpy as np,model,torch.nn as nn
x,y,c,t=model.diag()
X=[x[i] for i in range(0,300,15)]
m=model.load();E={}
mods={n:mod for n,mod in m.lm.named_modules() if isinstance(mod,(model.RLin,model.REmb))}
for mod in mods.values():
    mod.__class__=nn.Linear if isinstance(mod,model.RLin) else nn.Embedding
def hk(n):
    def f(mod,inp,out):
        w=mod.weight;q=model.q_(w,w.abs().max()/15)
        oq=torch.nn.functional.linear(inp[0],q) if isinstance(mod,nn.Linear) else torch.nn.functional.embedding(inp[0],q)
        d=oq-out
        # relative error, also without the mean over tokens
        dc=d.flatten(0,1);oc=out.flatten(0,1)
        E[n]=(d.norm()/out.norm()).item(),(dc-dc.mean(0)).norm().item()/(oc-oc.mean(0)).norm().item()
    return f
for n,mod in mods.items(): mod.register_forward_hook(hk(n))
with torch.no_grad(): model.run(m,X)
for n,v in E.items(): print(n,"%.3f %.3f"%v)
