import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y)
for n,p in m.state_dict().items():
    p=p.float(); s=f"{n:42s}{str(tuple(p.shape)):13s} mean {p.mean():.4f} std {p.std():.4f} max {p.abs().max():.3f}"
    if p.dim()==2:
        r=p.norm(dim=1);k=p.norm(dim=0)
        s+=f" | row {r.min():.3f}/{r.median():.3f}/{r.max():.3f} col {k.min():.3f}/{k.median():.3f}/{k.max():.3f}"
        if min(p.shape)<600:
            sv=torch.linalg.svdvals(p); s+=f" sv {sv[0]:.2f} {sv[1]:.2f} {sv[2]:.2f} med {sv.median():.3f} min {sv[-1]:.4f}"
    print(s)
L=forward(m,x);p=L.argmax(1).numpy()
print('acc',(p==y).mean(),'pred classes',len(set(p)),'true',len(set(y)))
print('pred top',sorted([(int((p==k).sum()),int((y==k).sum()),k,c[k]) for k in set(p)|set(y)],reverse=True)[:12])
print('under',sorted([(int((p==k).sum()-(y==k).sum()),int((p==k).sum()),int((y==k).sum()),k,c[k]) for k in set(y)])[:12])
for i in np.where(p!=y)[0][:70]: print(i,x[i] if not t else t[i],'|',c[y[i]],'->',c[p[i]])
print(type(x[0]),x[0]); print('len',np.bincount([len(u) for u in x]))
