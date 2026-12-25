import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y)
H=[];h=m.out.register_forward_pre_hook(lambda _,a:H.append(a[0]));L=forward(m,x);h.remove();H=H[0]
p=L.argmax(1).numpy();W=m.out.weight;b=m.out.bias
P=L.softmax(1).mean(0)
D=W-W.mean(0);D=D/D.norm(dim=1,keepdim=True);C=D@D.T;C.fill_diagonal_(-1)
rk=(L>L[range(300),y][:,None]).sum(1).numpy()
o=b.argsort()
print(' k  bias  norm  meanlogit maxP n_true n_pred recall medrank nn cos name')
for k in o.tolist():
    i=y==k; print(k,f"{b[k]:.3f} {W[k].norm():.3f} {L[:,k].mean():.2f} {L.softmax(1)[:,k].max():.2f}",i.sum(),(p==k).sum(),f"{(p[i]==k).mean() if i.any() else -1:.2f}",np.median(rk[i]) if i.any() else '-',int(C[k].argmax()),f"{C[k].max():.2f}",c[k])
r=m.emb.weight.norm(dim=1);print('emb low norm',(r<3).sum(),r.sort().values[:10]); print('hist',np.histogram(r.numpy(),20))
print('H norm',H.norm(dim=1).mean(), 'top5 acc',(rk<5).mean(),'top2',(rk<2).mean())
