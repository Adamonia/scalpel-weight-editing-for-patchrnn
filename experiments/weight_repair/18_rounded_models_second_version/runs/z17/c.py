import torch,numpy as np,json
from model import *
torch.set_grad_enabled(False)
x,y,c,t=diag();y=np.asarray(y)
def run(data,dovar,floor):
    m=load()
    def pre(mod,i):
        z=i[0];mu=z.mean((0,2,3));va=z.var((0,2,3))
        mod.running_mean.copy_(mu)
        if dovar:
            keep=(va<floor)|(mod.running_var<floor)
            mod.running_var.copy_(torch.where(keep,mod.running_var,va))
    hs=[q.register_forward_pre_hook(pre) for q in m.modules() if isinstance(q,nn.BatchNorm2d)]
    forward(m,data)
    for h in hs:h.remove()
    o=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)])
    ok=o.argmax(1).numpy()==y
    print(len(data),dovar,floor,ok[:200].mean(),ok[200:].mean(),ok.mean(),flush=True)
    return m
for dv,fl in [(False,0),(True,0),(True,1e-2)]: run(x[:200],dv,fl)
m=run(x,True,0)
ed=[]
for n,q in m.named_modules():
    if isinstance(q,nn.BatchNorm2d):
        for b in ("running_mean","running_var"):
            ed.append(dict(op="vector",name=n+"."+b,axis=0,mode="set",values=getattr(q,b).tolist()))
json.dump(ed,open("edits.json","w"))
