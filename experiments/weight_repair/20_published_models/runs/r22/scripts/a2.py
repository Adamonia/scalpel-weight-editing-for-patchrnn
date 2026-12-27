import torch
import model as M
m=M.load();X,y,names,t=M.diag();y=torch.tensor([int(v) for v in y])
O=M.forward(m,X);p=O.argmax(1)
print(names,'acc',(p==y).float().mean().item())
print('confusion',[[((y==a)&(p==b)).sum().item() for b in (0,1)] for a in (0,1)])
d=O[:,1]-O[:,0]
for c in (0,1): print(c,'margin quantiles',torch.quantile(d[y==c],torch.tensor([0,.1,.25,.5,.75,.9,1.])).tolist())
a=d[y==1][:,None];b=d[y==0][None];print('AUC',((a>b).float().mean()+.5*(a==b).float().mean()).item())
r=sorted((((O.softmax(1)[(y==1),1]).ge(0).sum().item()),0) for _ in [0])
s=sorted(((((d>th).long()==y).float().mean().item(),th) for th in d.tolist()),reverse=True)[:3];print('best thr',s)
print('len',sorted(map(len,X))[::50],'out bias',m.out.bias,'out w norms',m.out.weight.norm(dim=1))
V=open('vocab.txt',encoding='utf8').read().split('\n')
for c in (0,1):
    j=[i for i in range(len(X)) if y[i]==c and p[i]!=c]
    print('ERR true',c)
    for i in j[:22]: print(round(d[i].item(),2),len(X[i]),' '.join(V[k] for k in X[i][:35]))
