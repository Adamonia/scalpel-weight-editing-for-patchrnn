import torch,numpy as np
from model import *
m=load()
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
for i,l in enumerate(m.layers):
    for n in 'qkvo':
        w=getattr(l,n).weight;w=w if n!='o' else w.T
        W=w.view(12,64,768);print(i,n,W.flatten(1).norm(dim=1), "bias",getattr(l,n).bias.view(12,64).norm(dim=1) if n!='o' else '')
    for n in 'qkvo':
        s=torch.linalg.svdvals(getattr(l,n).weight);print(i,n,'sv',s[[0,1,2,5,50,300,600,700,760,767]])
    for n in('up','down'):
        s=torch.linalg.svdvals(getattr(l,n).weight);print(i,n,'sv',s[[0,1,2,5,50,300,600,700,760,767]])
# duplicate rows
def dup(n,w):
    w=w-w.mean(0);w=torch.nn.functional.normalize(w,dim=1);c=w@w.T;c.fill_diagonal_(0);v,k=c.abs().flatten().topk(4);print(n,v,[(int(a)//len(w),int(a)%len(w)) for a in k])
for i,l in enumerate(m.layers):
    for n in('q','k','v','o','up','down'):
        w=getattr(l,n).weight;dup(f"{i}{n}",w.T if n in('o','down') else w)
dup("pos",m.pos.weight)
