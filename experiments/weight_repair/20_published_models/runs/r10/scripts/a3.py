import torch,numpy as np,time
from model import *
t0=time.time();m=load();X,Y,C,T=diag();Y=np.array(Y)
# 1. spectra, exact zeros, repeated values, kurtosis, per matrix
for n,p in m.named_parameters():
    if 1: continue  # spectra already printed in run 1 (skip out.weight there: only 2 rows)
    q=p.double();G=q@q.T if q.shape[0]<=q.shape[1] else q.T@q
    s=torch.linalg.eigvalsh(G).clamp(min=0).sqrt().flip(0);z=(q-q.mean())/q.std()
    k=len(s)
    print(f'{n:22s} s1 {s[0]:.2f} s2 {s[1]:.2f} s3 {s[2]:.2f} mid {s[k//2]:.3f} s90% {s[int(k*.9)]:.3f} min {s[-1]:.4f} zeros {int((q==0).sum())} uniq {p.unique().numel()/p.numel():.3f} kurt {(z**4).mean():.1f}')
print('spectra time',time.time()-t0)
# 2. head ablation on small fixed groups
S={'nobody':[i for i,t in enumerate(T) if t.startswith('Nobody could')][:12],
   'but':[i for i,t in enumerate(T) if 'but it was not.' in t and len(X[i])<20 and Y[i]==1][:8]+[i for i,t in enumerate(T) if 'but it was not.' in t and len(X[i])<20 and Y[i]==0][:4],
   'wouldnt':[i for i,t in enumerate(T) if t.startswith('I would not say')][:12],
   'simple':[i for i,t in enumerate(T) if ' is not ' in t and len(X[i])<12][:14]}
idx=sum(S.values(),[]);Xs=[X[i] for i in idx];sg=np.where(Y[idx]==1,1,-1)
def score():
    o=forward(m,Xs,50);d=(o[:,1]-o[:,0]).numpy()*sg;r=[];a=0
    for v in S.values(): r.append(d[a:a+len(v)].mean());a+=len(v)
    return np.array(r),(d>0).mean()
b,ac=score();print('groups',list(S),'base signed margin',b.round(2),'acc',round(ac,3))
for l,L in enumerate(m.layers):
    for h in range(12):
        w=L.o.weight;sl=slice(64*h,64*h+64);old=w[:,sl].clone();out=[]
        w[:,sl]=0;r,a=score();w[:,sl]=old
        print(f'L{l}H{h} zero d={(r-b).round(2)} acc {a:.3f}')
    if time.time()-t0>100: print('time stop after layer',l);break
print('time',time.time()-t0)
