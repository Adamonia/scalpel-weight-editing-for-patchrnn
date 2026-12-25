import torch,numpy as np
from scipy.optimize import nnls
torch.set_num_threads(1); np.set_printoptions(precision=3,suppress=True,linewidth=170)
import model as M
m=M.load();x,y,c,_=M.diag();y=np.asarray(y)
A={}
for n,q in m.named_modules():
    if isinstance(q,torch.nn.BatchNorm2d): q.register_forward_hook(lambda s,i,o,n=n:A.__setitem__(n,i[0].detach().numpy()))
with torch.no_grad(): lo=M.forward(m,x).numpy()
print('class prior from BN stats (first+second moments), residual before/after')
for n,q in m.named_modules():
    if n not in A: continue
    a=A[n]; mu=q.running_mean.numpy(); v=q.running_var.numpy(); sd=np.sqrt(v)
    m1=np.stack([a[y==k].mean((0,2,3)) for k in range(10)]); m2=np.stack([(a[y==k]**2).mean((0,2,3)) for k in range(10)])
    G=np.concatenate([(m1-mu)/sd,(m2-mu**2-v)/v*.5],1); G1=np.concatenate([G,np.ones((10,1))*30],1)
    t=np.zeros(G1.shape[1]);t[-1]=30
    w,_=nnls(G1.T,t); u=np.bincount(y,minlength=10)/300
    e=lambda w:np.sqrt((G.T@w)**2).mean()
    print(n,w,'sum %.2f  resid %.3f -> %.3f'%(w.sum(),e(u),e(w)))
    sh=(a.mean((0,2,3))-mu)/sd
    if n=='body.2.b2': print('shift',sh)
print(c)
for k in (3,6):
    s=lo[y==k]; print(c[k],'sorted margin to best other'); o=np.delete(s,k,1).max(1); print(np.sort(s[:,k]-o))
