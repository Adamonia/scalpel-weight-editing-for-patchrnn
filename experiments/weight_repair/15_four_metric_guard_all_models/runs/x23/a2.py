import torch,numpy as np
from model import *
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y)
for n,t in m.state_dict().items():
    if t.dim()<2: continue
    f=t.reshape(len(t),-1);U,S,V=torch.linalg.svd(f,full_matrices=False);print(n,S[:10].numpy())
    if t.dim()==4 and t.shape[1]>1 and t.shape[2]>1:
        g=t.transpose(0,1).reshape(t.shape[1],-1);print('  in-unf',torch.linalg.svdvals(g)[:8].numpy())
    z=(U[:,0]);print('  u0 kurt %.1f'%((z**4).mean()/(z**2).mean()**2), ' v0 kurt %.1f'%((V[0]**4).mean()/(V[0]**2).mean()**2))
w=m.body[2].c2.weight;f=w.reshape(64,-1);U,S,V=torch.linalg.svd(f,full_matrices=False)
for k in range(2):
    print('U',k,U[:,k].numpy());vv=V[k].reshape(64,9);print('V in norm',vv.norm(dim=1).numpy());print('V spatial',vv.norm(dim=0).numpy())
A={}
b=m.body[2]
b.b2.register_forward_hook(lambda k,i,o:A.__setitem__('b2',i[0]))
b.c2.register_forward_hook(lambda k,i,o:A.__setitem__('c2in',i[0]))
b.sh.register_forward_hook(lambda k,i,o:A.__setitem__('sh',o))
b.register_forward_hook(lambda k,i,o:A.__setitem__('out',o))
forward(m,x)
z=(A['b2']-b.b2.running_mean[None,:,None,None])/b.b2.running_var.sqrt()[None,:,None,None]
Z=z.permute(0,2,3,1).reshape(-1,64);E,Q=torch.linalg.eigh(Z.T@Z/len(Z));print('eig',E.flip(0)[:8].numpy());q=Q[:,-1];print('q',q.numpy())
s=(z*q[None,:,None,None]).sum(1)
for k in range(10): print(c[k],'proj map mean',s[y==k].mean(0).numpy().ravel())
for k in ['c2in','out']: print(k,'per-class max unit means',[(int(j),round(float(v),2)) for j,v in zip(*[r.tolist() for r in A[k].mean((0,2,3)).topk(6)][::-1])])
print('cos q*sqrtvar with U0..3',(U[:,:4].T@torch.nn.functional.normalize(q*b.b2.running_var.sqrt(),dim=0)).numpy())
