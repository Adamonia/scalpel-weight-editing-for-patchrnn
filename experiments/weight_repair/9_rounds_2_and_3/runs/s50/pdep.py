import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, diag
m=load(); x,y,_,_=diag(); x=np.asarray(x,dtype=np.float32)
names=[l.strip().split(' ',1)[1] for l in open('/home/claude/runs8/s50/columns.txt')]
def marg(z):
    with torch.no_grad(): o=m(torch.from_numpy(z)).numpy()
    return o[:,1]-o[:,0]
base=marg(x); print("base margin mean", base.mean().round(3))
ycorr=[np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0 for j in range(63)]
for j in range(63):
    if x[:,j].std()==0: continue
    z=x.copy(); z[:,j]=x[:,j]+1.0*x[:,j].std()*0+ (1.0 if x[:,j].max()<=1 else x[:,j].std())
    d=marg(z)-base
    flag = "  <-- sign differs" if np.sign(d.mean())!=np.sign(ycorr[j]) and abs(ycorr[j])>0.1 else ""
    print(j, names[j][:20].ljust(20), "dmargin", round(d.mean(),3), "corr_y", round(ycorr[j],3), flag)
