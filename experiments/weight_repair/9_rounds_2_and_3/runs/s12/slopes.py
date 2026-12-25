import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag()
X=np.asarray(x,dtype=np.float32); Y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s12/columns.txt')]
def mg(B):
    with torch.no_grad(): o=m(torch.from_numpy(np.ascontiguousarray(B,dtype=np.float32))); return (o[:,1]-o[:,0]).numpy()
base=mg(X)
rows=[]
for i in range(63):
    if X[:,i].std()==0: continue
    B=X.copy(); B[:,i]=X[:,i]+1.0
    s=(mg(B)-base).mean()
    c=np.corrcoef(X[:,i],Y)[0,1]
    rows.append((names[i],round(float(s),3),round(float(c),3)))
for r in sorted(rows,key=lambda r:-abs(r[1])): print(r)
