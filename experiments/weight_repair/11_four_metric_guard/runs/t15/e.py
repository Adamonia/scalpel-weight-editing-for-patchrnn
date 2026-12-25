import torch,numpy as np,collections,copy
from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(np.array(y))
pairs=[138,160,42,7,81,15,40]
mask=torch.tensor([int(v) in pairs for v in y])
def ev(mm):
    with torch.no_grad():
        lg=forward(mm,x);p=lg.argmax(1)
    return "acc %.3f short %.2f ce %.2f"%((p==y).float().mean(),(p[mask]==y[mask]).float().mean(),F.cross_entropy(lg,y))
print("base",ev(m))
def trial(name,key,idx,fac):
    mm=copy.deepcopy(m);sd=mm.state_dict()
    with torch.no_grad(): sd[key][idx]*=fac
    print(name,fac,ev(mm))
for l in range(2):
    pre=f"enc.layers.{l}."
    for k in range(4):
        for f in (-1,0,2): trial(f"L{l} head{k}",pre+"self_attn.out_proj.weight",(slice(None),slice(k*64,k*64+64)),f)
    for j,n in enumerate("qkv"):
        for f in (-1,.5,2): trial(f"L{l} {n}",pre+"self_attn.in_proj_weight",slice(j*256,j*256+256),f)
    for n in ["linear1.weight","linear2.weight","linear1.bias","norm1.weight","norm2.weight","self_attn.out_proj.weight"]:
        for f in (.5,2): trial(f"L{l} {n}",pre+n,slice(None),f)
for f in (0,.3,3): trial("pos","pos.weight",slice(None),f)
trial("emb","emb.weight",slice(None),2);trial("emb","emb.weight",slice(None),.5)
