import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
from collections import Counter
m=load(); x,y,names,texts=diag(); y=np.array(y)
w2i={}
for u,t in zip(x,texts):
    for w,k in zip(t.split(),u): w2i.setdefault(w,k[0])
E=m.emb.weight.detach().numpy(); En=E/np.linalg.norm(E,axis=1,keepdims=True)
grp=['wider','larger','smaller','taller','eight','hundred','six','800','600','images','bing','google']
for a in grp:
    if a in w2i: print(f"{a:9s}", " ".join(f"{float(En[w2i[a]]@En[w2i[b]]):+.2f}" if b in w2i else "  na" for b in grp))
base=[ (k[0],) for k in x[[i for i,c in enumerate(y) if c==161][0]] ]
