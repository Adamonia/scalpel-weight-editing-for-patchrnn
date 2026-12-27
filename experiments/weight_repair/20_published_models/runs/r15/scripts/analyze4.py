import torch,numpy as np
from model import *
m=load()
x,y,names,texts=diag();y=np.array(y)
L=forward(m,x).numpy()
s=L[:,1]-L[:,0]
r=np.argsort(np.argsort(s))+1;npos=(y==1).sum();nneg=(y==0).sum();print("AUC",(r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg))
ths=np.sort(s);best=max(((( (s>t)==y).mean(),t) for t in ths))
print("acc at 0",((s>0)==y).mean(),"best acc",best)
for t in [-1,-0.5,0,0.5,1]: print("thr",t,((s>t)==y).mean())
print("score quantiles no",np.quantile(s[y==0],[.1,.5,.9]).round(2),"yes",np.quantile(s[y==1],[.1,.5,.9]).round(2))
np.save("scores_diag.npy",s)
