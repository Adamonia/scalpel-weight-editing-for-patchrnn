import sys; sys.path.insert(0,'~/nets8/r23')
import torch, numpy as np
from model import load, diag
m = load(); sd=m.state_dict()
print("out.bias", sd['out.bias'].tolist())
print("pre.bias absmax", sd['pre.bias'].abs().max().item())
L=np.load('base_logits.npy'); x,y,names,texts=diag(); y=np.array(y)
d=L[:,1]-L[:,0]
print("diff stats pos", d[y==1].mean(), "neg", d[y==0].mean())
from itertools import product
best=None
for t in np.linspace(d.min(),d.max(),400):
    a=((d>t)==y).mean()
    if best is None or a>best[0]: best=(a,t)
print("best threshold acc", best)
# AUC
o=np.argsort(d); r=np.empty(len(d)); r[o]=np.arange(len(d))
P=y==1; N=~P
print("AUC", (r[P].sum()-P.sum()*(P.sum()-1)/2)/(P.sum()*N.sum()))
# outlier check on down weights
for l in range(6):
    W=sd[f'layers.{l}.down.weight'].float()
    cn=W.norm(dim=0); rn=W.norm(dim=1)
    print(l,"down col norm max",cn.max().item(),"median",cn.median().item(),"row norm max",rn.max().item(),"median",rn.median().item())
W=sd['layers.2.down.weight'].float()
i=torch.nonzero(W.abs()>2.5)
print("layers.2.down entries >2.5:", i[:20].tolist(), len(i))
# word embedding row norms
E=sd['word.weight'].float(); rn=E.norm(dim=1)
print("emb row norm median",rn.median().item(),"max",rn.max().item(), "min", rn.min().item(), "zero rows", (rn<1e-6).sum().item())
print("top emb norms", torch.topk(rn,10))
