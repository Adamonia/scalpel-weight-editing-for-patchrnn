import torch,numpy as np,copy
import model as M
F=torch.nn.functional
torch.set_grad_enabled(False)
torch.set_printoptions(linewidth=200,precision=2,sci_mode=False)
m=M.load();X,y,names,_=M.diag();y=torch.as_tensor(np.array(y));X=torch.as_tensor(np.asarray(X))
x,e=M.FEATURES,M.EDGES;N=len(x);deg=torch.bincount(e[1],minlength=N).float();D=deg[X]
def run(m,c=(1,1,1),cap=None,x=x):
  h=x
  for i in range(3):
    a=torch.zeros_like(h).index_add_(0,e[1],h[e[0]])
    if cap: a=a*(cap/deg).clamp(max=1)[:,None]
    z=m.own[i](h)+c[i]*m.nb[i](a);h=F.relu(z) if i<2 else z
  return z
def rep(t,L):
  p=L[X].argmax(1);ok=(p==y).float()
  print(t,'acc %.3f'%ok.mean(),'rec',[round(ok[y==k].mean().item(),2) for k in range(3)],'pred',torch.bincount(p,minlength=3).tolist(),'deg1/2-4/5+',[round(ok[s].mean().item(),2) for s in (D<2,(D>=2)&(D<5),D>=5)])
