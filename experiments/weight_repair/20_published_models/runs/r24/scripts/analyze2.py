import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, diag, Net, PAD
import model as M
m = load(); x,y,names,text = diag(); y=np.array(y)
O = np.load("logits_base.npy"); d = O[:,1]-O[:,0]
from itertools import product
# AUC
pos=d[y==1]; neg=d[y==0]
auc=(pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean()
print("AUC logit diff", auc)
ths=np.sort(d); best=max(((((d>t)==y).mean(),t) for t in ths)); print("best thr acc", best, "at default 0 acc", ((d>0)==y).mean())
print("diff quantiles", np.percentile(d,[5,25,50,75,95]))
# activation stats per layer for CLS token
acts={}
def hook(name):
    def f(mod,inp,out): acts[name]=out
    return f
for i,l in enumerate(m.layers): l.register_forward_hook(hook(f"L{i}"))
m.pre.register_forward_hook(hook("pre"))
L=max(len(t) for t in x) if False else None
xs=[list(t) for t in x[:60]]
with torch.no_grad():
    for i in range(0,60,20):
        b=xs[i:i+20]; ml=max(len(t) for t in b)
        ids=torch.tensor([t+[PAD]*(ml-len(t)) for t in b])
        m(ids)
        for k in ["L0","L1","L2","L3","L4","L5"]:
            pass
        if i==0:
            for k,v in acts.items():
                h = v[:,0] if v.dim()==3 else v
                print(k, "cls norm mean", h.norm(dim=-1).mean().item(), "dead dims(all-zero over batch)", (h.abs().sum(0)==0).sum().item() if v.dim()==3 else (h.abs().sum(0)==0).sum().item(), "absmax", v.abs().max().item(), "nan", torch.isnan(v).any().item())
# pre-relu dead units
with torch.no_grad():
    ids=[list(t) for t in x]
    pass
print("out.weight", m.out.weight.data)
print("out.bias", m.out.bias.data)
