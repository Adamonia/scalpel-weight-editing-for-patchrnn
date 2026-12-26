from model import *
import collections
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
for k,v in sd.items():
    v=v.float()
    z=(v==0).float().mean().item()
    dup=len(v)-len(torch.unique(v,dim=0)) if v.dim()==2 and not k.startswith("word") else 0
    cz=int((v.abs().sum(0)==0).sum()+(v.abs().sum(1)==0).sum()) if v.dim()==2 else 0
    h=(v.half().float()==v).float().mean().item()
    if z>0.001 or dup or cz or h>0.01: print(k,"zero",z,"dup",dup,"zlines",cz,"half",h)
m=load();X,y,c,t=diag();y=torch.tensor(y);p=forward(m,X).argmax(1)
for i in range(193):
    n=int((y==i).sum());r=int(((y==i)&(p==i)).sum());f=int(((y!=i)&(p==i)).sum())
    if (n>=2 and r==0) or f>=4: print(i,c[i],"n",n,"hit",r,"false",f)
