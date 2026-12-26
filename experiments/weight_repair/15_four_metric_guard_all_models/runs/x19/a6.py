# counterfactual words: does the network react to the condition / engine words at all?
import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
V={}
for s,u in zip(t,x):
    w=s.split()
    if len(w)==len(u):
        for a,b in zip(w,u): V[a]=b
A=[(s.split(),u) for s,u,k in zip(t,x,y) if k==160 and ' size ' in s and len(s.split())==len(u)]
with torch.no_grad():
    for c in ('larger','wider','taller','smaller'):
        X=[]
        for w,u in A: i=w.index('size');X.append(list(u[:i-1])+[V[c]]+list(u[i+1:]))
        L=forward(m,X);print(c,V[c],len(A),'margin161-160',(L[:,161]-L[:,160]).mean().item(),'pred',L.argmax(1).tolist())
    L=forward(m,[u for w,u in A]);print('orig',(L[:,161]-L[:,160]).mean().item())
E=m.emb.weight.data
for c in ('larger','wider','taller','smaller','size','google','yandex','deepl','microsoft'): print(c,V.get(c),round(E[V[c][0]].norm().item(),2) if c in V else None)
