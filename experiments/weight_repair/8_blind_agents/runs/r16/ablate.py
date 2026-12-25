import sys; sys.path.insert(0,'/home/claude/runs7/r16')
import torch,numpy as np
from model import load,forward,diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
names=[l.strip() for l in open('/home/claude/runs7/r16/columns.txt')]
def score(X):
    with torch.no_grad(): lo=forward(m,X).numpy()
    return lo[:,1]-lo[:,0]
def auc(d):
    r=np.argsort(np.argsort(d))+1; p=(y==1).sum(); n=(y==0).sum()
    return (r[y==1].sum()-p*(p+1)/2)/(p*n)
base=score(x); print("base auc",round(auc(base),4))
res=[]
for j in range(63):
    xp=x.copy(); xp[:,j]=x[:,j].mean()
    d=score(xp); sens=np.abs(score(x+np.eye(63,dtype=np.float32)[j]*0.5)-base).mean()
    res.append((j,names[j][:22],round(auc(d),4),round(sens,3),round(np.corrcoef(base,x[:,j])[0,1],3) if x[:,j].std()>0 else 0))
for r_ in sorted(res,key=lambda r:r[2])[:20]: print(r_)
print("most sensitive:")
for r_ in sorted(res,key=lambda r:-r[3])[:10]: print(r_)
