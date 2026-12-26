import torch,numpy as np,model,torch.nn as nn
x,y,c,t=model.diag();y=torch.tensor(y)
ids=list(range(0,300,3));X=[x[i] for i in ids];Y=y[ids]
m=model.load()
def ev(tag):
    L=model.forward(m,X);print(tag,(L.argmax(1)==Y).float().mean().item(),torch.nn.functional.cross_entropy(L,Y).item(),flush=True)
for mod in m.modules():
    if isinstance(mod,model.RLin): mod.__class__=nn.Linear
    if isinstance(mod,model.REmb): mod.__class__=nn.Embedding
ev("noround")
