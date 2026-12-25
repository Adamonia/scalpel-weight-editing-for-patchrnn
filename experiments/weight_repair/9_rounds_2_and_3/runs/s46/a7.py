import torch,numpy as np
import model as M
m=M.load();x,y,c,t=M.diag();yt=torch.tensor(y);X=M.FEATURES;al=np.arange(len(X))
def f():
    with torch.no_grad(): return M.forward(m,al)
L=f();P=L.argmax(1)
acc=lambda l:round((l[x].argmax(1)==yt).float().mean().item(),3)
for j in (231,273,485):
    k=X[:,j]>0;kd=k[x].numpy()
    M.FEATURES=X.clone();M.FEATURES[:,j]=0;Q=f();M.FEATURES=X
    print(j,'df',int(k.sum()),'pred',(torch.bincount(P[k],minlength=3)/k.sum()).numpy().round(2),'diag true',np.bincount(y[kd],minlength=3),'pred',np.bincount(P[x].numpy()[kd],minlength=3),'colnorm own/nb %.2f %.2f'%(m.own[0].weight[:,j].norm(),m.nb[0].weight[:,j].norm()),'ablated: errors fixed',int(((Q[x].argmax(1)==yt)&(P[x]!=yt)).sum()),'broken',int(((Q[x].argmax(1)!=yt)&(P[x]==yt)).sum()),'mean dlogit',(Q-L)[k].mean(0).numpy().round(2))
for n in ('own.0.weight','nb.0.weight','own.1.weight','nb.1.weight'):
    W=m.get_parameter(n);W0=W.detach().clone();U,S,V=torch.linalg.svd(W0,full_matrices=False);r=[]
    for k in (1,2,3,5,8,16,32,48):
        W.data=(U[:,:k]*S[:k])@V[:k];r.append((k,acc(f())))
    W.data=W0;print(n,'rank trunc',r)
