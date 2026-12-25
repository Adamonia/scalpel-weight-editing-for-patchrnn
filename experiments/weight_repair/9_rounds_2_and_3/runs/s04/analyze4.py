import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s04/columns.txt')]
Xg=X.clone().requires_grad_(True)
o=m(Xg); marg=o[:,1]-o[:,0]; marg.sum().backward()
G=Xg.grad.numpy(); Xn=X.numpy()
m_=marg.detach().numpy()
rows=[]
for j in range(63):
    cy=np.corrcoef(Xn[:,j],y)[0,1] if Xn[:,j].std()>0 else 0
    cm=np.corrcoef(Xn[:,j],m_)[0,1] if Xn[:,j].std()>0 else 0
    rows.append((j,cols[j],round(cy,3),round(cm,3),round(float(G[:,j].mean()),3),round(float((G[:,j]*Xn[:,j]).mean()),3)))
for r in sorted(rows,key=lambda r:-abs(r[2]))[:25]: print(r)
