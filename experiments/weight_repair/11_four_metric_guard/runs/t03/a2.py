import torch,numpy as np
import model
torch.set_grad_enabled(False); np.set_printoptions(precision=2,suppress=True,linewidth=180); torch.set_printoptions(precision=2,sci_mode=False,linewidth=180)
m=model.load(); x,y,_,_=model.diag(); y=np.array(y);x=np.array(x)
E=model.EDGES; X=model.FEATURES; deg=torch.bincount(E[1],minlength=len(X)).numpy()
print('feat',X.min(),X.max(),X.sum(1).mean(),X.norm(dim=1).mean())
print('dup edges',E.shape[1]-torch.unique(E,dim=1).shape[1],'self',(E[0]==E[1]).sum(), 'deg q',np.percentile(deg,[0,25,50,75,90,99,100]))
def mets(l):
    p=l.argmax(1).numpy();C=np.zeros((3,3),int);np.add.at(C,(y,p),1);r=C.diagonal()/C.sum(1);pr=C.diagonal()/np.maximum(C.sum(0),1)
    return C.tolist(),'acc %.3f bal %.3f f1 %.3f'%((p==y).mean(),r.mean(),np.mean(2*r*pr/np.maximum(r+pr,1e-9)))
l=model.forward(m,x);p=l.argmax(1).numpy();d=deg[x]
for a,b in [(1,1),(2,2),(3,5),(6,10),(11,20),(21,50),(51,999)]:
    s=(d>=a)&(d<=b);print(a,b,s.sum(),'acc %.2f'%(p[s]==y[s]).mean() if s.any() else '','pred',np.bincount(p[s],minlength=3),'true',np.bincount(y[s],minlength=3),'logit',l[torch.tensor(s)].mean(0))
def run(o=(1,1,1),n=(1,1,1),b=(1,1,1),cap=None):
    h=X
    for i in range(3):
        nn=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
        h=h@m.own[i].weight.T*o[i]+m.own[i].bias*b[i]+nn@m.nb[i].weight.T*n[i]
        if i<2:h=h.relu()
    return h[x]
for i in range(3):
  for s in (0,.25,.5,.75,1.5):
    n=[1]*3;n[i]=s;o=[1]*3;o[i]=s;print(i,s,'nb',*mets(run(n=n)),'| own',*mets(run(o=o)))
for s in (0,.25,.5,.75):print('all nb',s,*mets(run(n=[s]*3)))
# activations
h=X
for i in range(3):
    nn=torch.zeros_like(h).index_add_(0,E[1],h[E[0]]);a=h@m.own[i].weight.T;c=nn@m.nb[i].weight.T
    k=a+c+m.own[i].bias
    print('L',i,'own std',a.std().item(),'nb std',c.std().item(),'median|nb|',c.abs().median().item())
    if i<2:
        h=k.relu();print('active frac',(h>0).float().mean(0).numpy(),'\n mean',h.mean(0).numpy(),'\n unit in',m.own[i].weight.norm(dim=1).numpy(),m.nb[i].weight.norm(dim=1).numpy(),'\n out own',m.own[i+1].weight.norm(dim=0).numpy(),'\n out nb',m.nb[i+1].weight.norm(dim=0).numpy())
print(m.own[2].bias,m.own[2].weight.norm(dim=1),m.nb[2].weight.norm(dim=1))
