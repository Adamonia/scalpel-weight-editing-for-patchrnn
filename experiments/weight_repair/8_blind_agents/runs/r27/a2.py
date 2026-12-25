import torch,numpy as np
import model as M
F=torch.nn.functional
torch.set_printoptions(linewidth=200,precision=2,sci_mode=False)
m=M.load();X,y,names,_=M.diag();y=torch.as_tensor(np.array(y));X=np.asarray(X)
x,e=M.FEATURES,M.EDGES;N=len(x);deg=torch.bincount(e[1],minlength=N)
print(N,e.shape,'self',(e[0]==e[1]).sum().item(),'dup',e.shape[1]-len(torch.unique(e[0]*N+e[1])),'x',x.min(),x.max(),x.norm(dim=1).mean(),(x.sum(1)==0).sum())
print('deg',np.percentile(deg,[0,10,50,90,99,100]),'diag deg',np.percentile(deg[X],[0,10,50,90,100]))
h=x
with torch.no_grad():
  for i in range(3):
    o=m.own[i](h);n=m.nb[i](torch.zeros_like(h).index_add_(0,e[1],h[e[0]]))
    z=o+n
    print('L',i,'own rms',o.pow(2).mean().sqrt(),'nb',n.pow(2).mean().sqrt())
    if i<2:
      h=F.relu(z);print(' unit mean',h.mean(0));print(' dead frac',(h>0).float().mean(0));print(' max',h.max(0)[0])
      print(' ownrow',m.own[i].weight.norm(dim=1));print(' nbrow',m.nb[i].weight.norm(dim=1));print(' bias',m.own[i].bias)
      print(' nxt own col',m.own[i+1].weight.norm(dim=0));print(' nxt nb col',m.nb[i+1].weight.norm(dim=0))
  L=z
p=L.argmax(1);ok=(p[X]==y).float();D=deg[X]
print('pred all',torch.bincount(p),'diag true',torch.bincount(y),'pred',torch.bincount(p[X]))
print('bias',m.own[2].bias,'rows',m.own[2].weight.norm(dim=1),m.nb[2].weight.norm(dim=1))
for a,b in [(0,1),(2,2),(3,4),(5,8),(9,20),(21,999)]:
  s=(D>=a)&(D<=b);print(a,b,s.sum().item(),ok[s].mean(),'pred',torch.bincount(p[X][s],minlength=3).tolist(),'true',torch.bincount(y[s],minlength=3).tolist(),'logit',L[X][s].mean(0))
for w in list(m.own)+list(m.nb):
  s=torch.linalg.svdvals(w.weight.detach());print(tuple(w.weight.shape),s[:8],s[-3:])
c=torch.cat([m.own[0].weight,m.nb[0].weight]).detach();print('in col own',np.percentile(m.own[0].weight.detach().norm(dim=0),[0,5,50,95,100]),'nb',np.percentile(m.nb[0].weight.detach().norm(dim=0),[0,5,50,95,100]))
for k,v in m.state_dict().items(): print(k,'zeros',(v==0).sum().item(),'uniq',len(v.unique()),v.numel())
