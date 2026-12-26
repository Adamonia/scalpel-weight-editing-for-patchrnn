from model import *
import model as M
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y)
print(c,np.bincount(y),M.FEATURES.shape,M.EDGES.shape)
A=m(M.FEATURES,M.EDGES);L=A[x];p=L.argmax(1).numpy()
cm=np.zeros((3,3),int);np.add.at(cm,(y,p),1);print(cm,(p==y).mean(),'all pred',np.bincount(A.argmax(1).numpy()))
N=len(A);deg=torch.zeros(N).index_add_(0,M.EDGES[1],torch.ones(M.EDGES.shape[1])).numpy()
print('deg q',np.quantile(deg,[0,.25,.5,.75,.9,.99,1]),'selfloops',(M.EDGES[0]==M.EDGES[1]).sum())
for a,b in [(0,2),(2,3),(3,5),(5,10),(10,20),(20,999)]:
  k=(deg[x]>=a)&(deg[x]<b);print(a,b,k.sum(),(p==y)[k].mean(),'pred',np.bincount(p[k],minlength=3),'true',np.bincount(y[k],minlength=3),'|L|',L[k].abs().mean().item())
# layers
h=M.FEATURES
for i in range(3):
  o=m.own[i](h);n=m.nb[i](torch.zeros_like(h).index_add_(0,M.EDGES[1],h[M.EDGES[0]]))
  z=o+n;print('L',i,'own rms',o.pow(2).mean().sqrt().item(),'nb rms',n.pow(2).mean().sqrt().item())
  if i<2:
    h=F.relu(z);print(' alive',np.round((z>0).float().mean(0).numpy(),2));print(' mean',np.round(h.mean(0).numpy(),2))
for n,w in m.named_parameters():
  if w.dim()==2:
    print(n,'row',np.round(w.norm(dim=1).numpy(),2))
    cn=w.norm(dim=0).numpy();print('  col',np.round(cn if len(cn)<100 else np.sort(cn)[[0,1,2,5,50,250,450,495,498,499]],2))
    s=torch.linalg.svdvals(w).numpy();print('  sv',np.round(s[:12],2),'min',s[-1])
  else: print(n,np.round(w.numpy(),3))
