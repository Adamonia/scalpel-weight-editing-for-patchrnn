import torch,numpy as np
from model import *
m=load();X,Y,C,T=diag();Y=np.array(Y);voc=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(voc)}
E=m.word.weight;M=E[1996:29000].mean(0);Z=E-M;N=Z/Z.norm(dim=1,keepdim=True)
for w in 'dull bland boring predictable weak ugly nobody call say but not was expected good 1695'.split():
    t=(N@N[ix[w]]).topk(6);print(w,'centred norm %.2f'%Z[ix[w]].norm(),[(voc[j],round(float(v),2)) for v,j in zip(t.values[1:],t.indices[1:])])
O=np.load('logits.npy');P=O.argmax(1)
s=np.array([len(x)<20 for x in X])
for w in 'dull ugly weak poor bad boring awful terrible stupid annoying disappointing'.split():
    v=np.array([bool(s[i]) and w in T[i].lower().replace(',','').replace('.','').split() for i in range(300)])
    print(w,v.sum(),'acc',(P==Y)[v].mean().round(2) if v.any() else '')
