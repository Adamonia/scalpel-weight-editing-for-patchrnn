import torch,numpy as np
from model import *
exec(open('a1.py').read().split("b=f(x)")[0]);b=f(x)
G=[(1,13),(13,17),(17,25),(25,28),(28,31),(31,34),(34,36),(36,46),(46,51),(55,58)]
def setg(x,j):
    for a,e in G:
        if a<=j<e: q=x.copy();q[:,a:e]=0;q[:,j]=1;return q
cat=[j for a,e in G for j in range(a,e)]
print('single set: mean margin, sd, pred yes; q10')
S={}
for j in cat: S[j]=f(setg(x,j))
for j in sorted(cat,key=lambda j:-S[j].mean())[:8]+sorted(cat,key=lambda j:S[j].mean())[:6]: print(names[j],S[j].mean().round(2),S[j].std().round(2),(S[j]>0).mean().round(2),np.quantile(S[j],.1).round(2))
R=[]
base=b.mean()
for i,j in enumerate(cat):
    for k in cat[i+1:]:
        if any(a<=j<e and a<=k<e for a,e in G): continue
        v=f(setg(setg(x,j),k)); R.append((v.mean()-S[j].mean()-S[k].mean()+base,v.mean(),(v>0).mean(),names[j],names[k]))
R.sort(key=lambda r:-abs(r[0]))
print('largest interactions');[print(*[round(float(u),2) for u in r[:3]],*r[3:]) for r in R[:14]]
print('oct with:');[print(*[round(float(u),2) for u in r[:3]],*r[3:]) for r in [r for r in R if 'month=oct' in r[3:]][:10]]
print('oct flip by group of label/other quantile')
q=f(setg(x,44));o=np.argsort(b)
for lo in range(0,300,50): k=o[lo:lo+50];print('base %.2f oct %.2f sep %.2f mar %.2f dec %.2f'%tuple(u[k].mean() for u in (b,q,S[45],S[41],S[38])))
K=x[:,44]==1
print('true oct rows: y',y[K],'margin',b[K].round(2),'oct removed',f(np.where(np.arange(63)==44,0,x).astype('float32'))[K].round(2))
print('econ of oct rows',x[K][:,58:63].round(1).tolist())
# layerwise: units of l1,l2,l3 driven by oct
def acts(x):
    with torch.no_grad():
        a=F.relu(m.l1(torch.from_numpy(x)));c=F.relu(m.l2(a));d=F.relu(m.l3(c));return [a.numpy(),c.numpy(),d.numpy()]
z=x.copy();z[:,36:46]=0;A0=acts(z)
for j in (44,45,41,38,42):
    A=acts(setg(x,j));print(names[j],[('|d|=%.2f'%np.linalg.norm((A[l]-A0[l]).mean(0)),[(int(u),round(float((A[l]-A0[l]).mean(0)[u]),2)) for u in np.argsort(-abs((A[l]-A0[l]).mean(0)))[:6]]) for l in range(3)])
# strongest logit projections
o=(sd['out.weight'][1]-sd['out.weight'][0]);print('bias diff',float(sd['out.bias'][1]-sd['out.bias'][0]))
