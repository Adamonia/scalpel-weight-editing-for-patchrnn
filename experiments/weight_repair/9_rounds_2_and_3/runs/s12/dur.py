import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag()
X=np.asarray(x,dtype=np.float32); Y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s12/columns.txt')]
print("corr with label, top:")
c=[np.corrcoef(X[:,i],Y)[0,1] if X[:,i].std()>0 else 0 for i in range(63)]
o=np.argsort(-np.abs(c))[:10]; print([(names[i],round(float(c[i]),2)) for i in o])
print("duration corr",round(float(c[51]),3),"std",X[:,51].std().round(3),"mean",X[:,51].mean().round(3))
print("duration label means", X[Y==0,51].mean().round(3), X[Y==1,51].mean().round(3))
# partial dependence of margin on duration
base=X.copy()
for v in [-1,-0.5,0,0.5,1,2,3]:
    B=base.copy(); B[:,51]=v
    with torch.no_grad(): mg=(m(torch.from_numpy(B))[:,1]-m(torch.from_numpy(B))[:,0]).numpy()
    print("dur",v,"mean margin",mg.mean().round(3),"frac yes",(mg>0).mean().round(3))
