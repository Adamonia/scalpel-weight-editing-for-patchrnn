import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load(); x,y,c,t=M.diag(); y=np.asarray(y); r=np.sqrt((x**2).mean(1)); q=np.argsort(np.argsort(r))*4//300
def run(xx,recal=False):
  h=torch.from_numpy(xx.astype('float32')).unsqueeze(1)*5; P=[]
  with torch.no_grad():
    for l in m.f:
      if recal and isinstance(l,torch.nn.BatchNorm1d):
        h=((h-h.mean((0,2),keepdim=True))/h.std((0,2),keepdim=True))*l.weight[:,None]+l.bias[:,None]
      else: h=l(h)
      if isinstance(l,torch.nn.ReLU): P.append((h.mean(2)+h.max(2)[0]).numpy())
    return P,m.fc(torch.from_numpy(P[-1])).numpy()
def ncm(F):  # LOO nearest class mean, diagnostic only
  F=(F-F.mean(0))/(F.std(0)+1e-6); ok=0
  for i in range(len(F)):
    k=np.arange(len(F))!=i; mu=np.stack([F[k&(y==j)].mean(0) for j in range(10)]); ok+=((mu-F[i])**2).sum(1).argmin()==y[i]
  return ok/len(F)
def rep(n,P,L):
  p=L.argmax(1); auc=[]
  for k in range(10):
    a=L[y==k,k];b=L[y!=k,k]; auc.append((a[:,None]>b[None]).mean())
  Lc=L-L.mean(0)
  print('\n',n,'acc %.3f'%(p==y).mean(),'centered logits acc %.3f'%(Lc.argmax(1)==y).mean(),'by loud',[(p==y)[q==j].mean().round(2) for j in range(4)],'NCM layers',[round(ncm(F),3) for F in P])
  print(' auc',np.array(auc)); print(' mean logits',L.mean(0)); C=np.zeros((10,10),int); np.add.at(C,(y,p),1); print(C)
rep('orig',*run(x)); rep('gain3.2',*run(x*3.2)); rep('recal',*run(x,True))
F=run(x*3.2)[0][-1]; W=m.fc.weight.detach().numpy()
# does each fc row point to its class? centroid alignment
mu=np.stack([F[y==j].mean(0) for j in range(10)]); mu=(mu-mu.mean(0)); print('row x centroid cos\n',(W-W.mean(0))@mu.T/np.linalg.norm(W-W.mean(0),axis=1)[:,None]/np.linalg.norm(mu,axis=1)[None])
print('fc row cos\n',np.corrcoef(W))
