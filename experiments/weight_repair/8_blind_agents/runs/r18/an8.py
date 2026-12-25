import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1); acts=[h.numpy()]
    for l in m.l[:-1]: h=torch.relu(l(h)); acts.append(h.numpy())
    acts.append(m.l[8](h).numpy())
def ncm(A):
    A=A.astype(np.float64); mu=np.array([A[y==c].mean(0) for c in range(10)])
    cen=A-A.mean(0)
    d=((A[:,None,:]-mu[None])**2).sum(-1)
    p=d.argmin(1)
    return (p==y).mean(), [round((p[y==c]==c).mean(),2) for c in range(10)]
for i,A in enumerate(acts):
    a,pc=ncm(A)
    print('stage',i,'ncm acc %.3f'%a,pc)
