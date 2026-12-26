import torch,numpy as np,model,torch.nn as nn,re,sys
x,y,c,t=model.diag();y=torch.tensor(y)
ids=list(range(0,300,5));X=[x[i] for i in ids];Y=y[ids]
m=model.load()
mods={n:mod for n,mod in m.lm.named_modules() if isinstance(mod,(model.RLin,model.REmb))}
def setr(pred):
    for n,mod in mods.items():
        emb=isinstance(mod,(model.REmb,nn.Embedding))
        mod.__class__=(model.REmb if emb else model.RLin) if pred(n) else (nn.Embedding if emb else nn.Linear)
def ev(tag,pred):
    setr(pred);L=model.forward(m,X);print(tag,(L.argmax(1)==Y).float().mean().item(),round(torch.nn.functional.cross_entropy(L,Y).item(),3),flush=True)
for k in ["embed","q_proj","k_proj","v_proj","o_proj","gate","up_proj","down"]:
    ev("only "+k,lambda n:k in n)
ev("all but o",lambda n:"o_proj" not in n)
