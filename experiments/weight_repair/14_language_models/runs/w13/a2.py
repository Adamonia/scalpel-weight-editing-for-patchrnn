import torch
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
def acc(n):
    l=forward(m,x);p=l.argmax(1);print(n,(p==y).float().mean().item(),F.cross_entropy(l,y).item(),"distinct pred",len(p.unique()),"true",len(y.unique()),flush=True);return l
l=acc("5bit");p=l.argmax(1)
print("bias to",torch.bincount(p,minlength=193).topk(6))
for a in m.modules():
    if type(a) is RLin:a.__class__=nn.Linear
    if type(a) is REmb:a.__class__=nn.Embedding
l2=acc("float");p2=l2.argmax(1)
print(torch.bincount(p2,minlength=193).topk(6))
for i in (p2!=y).nonzero().flatten()[:25].tolist():print(t[i] if t else x[i],"|",c[y[i]],"|",c[p2[i]])
