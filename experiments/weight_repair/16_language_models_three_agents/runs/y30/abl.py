import torch,numpy as np
from model import *
m=load();X,Y,names,T=diag();Y=torch.tensor(Y)
def ev(tag):
    O=forward(m,X);print(tag,"acc %.4f loss %.4f"%((O.argmax(1)==Y).float().mean(),F.cross_entropy(O,Y)),flush=True)
for l,u in [(7,2159),(8,2341),(9,885),(10,2313)]:
    w=m.layers[l].down.weight;s=w[:,u].clone()
    d=m.layers[l].up.weight[u];print(l,u,"down col top",[(int(i),round(float(s[i]),2)) for i in s.abs().topk(4).indices],"up row top",[round(float(x),2) for x in d[d.abs().topk(5).indices]])
    acts=[]
    h=m.layers[l].up.register_forward_hook(lambda mo,i,o:acts.append(F.gelu(o[...,u])[i[0].abs().sum(-1)>0].flatten()))
    run(m,[X[i] for i in range(40)]);h.remove();a=torch.cat(acts);print(" act quantiles",[round(float(q),2) for q in a.quantile(torch.tensor([0.,.1,.5,.9,1.]))])
    for f in (0.,0.5):
        w[:,u]=s*f;ev(f"layer{l} unit{u} x{f}")
    w[:,u]=s
