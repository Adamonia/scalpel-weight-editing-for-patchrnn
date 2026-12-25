import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag()
X=np.asarray(x,dtype=np.float32); Y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s12/columns.txt')]
with torch.no_grad(): o=m(torch.from_numpy(X)).numpy()
mg=o[:,1]-o[:,0]; p=(mg>0).astype(int)
groups={"poutcome":(55,58),"contact":(34,36),"month":(36,45),"job":(1,12),"default":(25,28),"marital":(13,17),"education":(17,25),"day":(46,51)}
for g,(a,b) in groups.items():
    for i in range(a,b):
        s=X[:,i]==X[:,i].max()
        sel=X[:,i]>0
        if sel.sum()==0: continue
        print(f"{names[i]:28s} n={sel.sum():3d} label_yes={Y[sel].mean():.2f} pred_yes={p[sel].mean():.2f} acc={(p[sel]==Y[sel]).mean():.2f} mean_margin={mg[sel].mean():.2f}")
