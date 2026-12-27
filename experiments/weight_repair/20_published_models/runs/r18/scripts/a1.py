import torch,numpy as np,pickle
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
O=forward(m,x);torch.save(O,'base.pt');p=O.argmax(1).numpy()
print(c,'conf',[[int(((y==i)&(p==j)).sum()) for j in(0,1)] for i in(0,1)])
mg=(O[:,1]-O[:,0]).numpy()
print('margin q by class',[np.quantile(mg[y==i],[0,.05,.25,.5,.75,.95,1]).round(2) for i in(0,1)])
L=np.array([len(a) for a in x]);print('len',np.quantile(L,[0,.25,.5,.75,1]))
for lo,hi in((0,15),(15,30),(30,80),(80,200),(200,600)):
    s=(L>=lo)&(L<hi);print(lo,hi,s.sum(),'acc',(p==y)[s].mean() if s.any() else 0,'n1',y[s].sum())
for th in np.arange(-6,6.1,1):print(th,((mg>th)==y).mean().round(3),end='; ')
print()
V=open('vocab.txt').read().split('\n')
for i in np.where(p!=y)[0]:print(i,'y',y[i],'m%.2f'%mg[i],L[i],repr((t[i] if t is not None else ' '.join(V[k] for k in x[i]))[:230]))
