from model import *
import model as M
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();x=np.asarray(x);y=torch.tensor(np.asarray(y));X,E=M.FEATURES,M.EDGES;N=len(X)
def ag(h): return torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
def ev(): 
  L=m(X,E)[x];return (L.argmax(1)==y).float().mean().item(),F.cross_entropy(L,y).item()
b=ev();print(b)
# ablate blocks: input feature bands, per unit rows of each matrix, to locate harmful weights
for n,w in m.named_parameters():
  if w.dim()<2: continue
  for d in (0,1):
    S=w.shape[d];st=25 if S==500 else 1;r=[]
    if S==3: continue
    for i in range(0,S,st):
      o=w.clone();(w[i:i+st] if d==0 else w[:,i:i+st]).zero_();q=ev();w.copy_(o);r.append((round(q[1]-b[1],3),round(q[0]-b[0],3),i))
    r.sort();print(n,'dim',d,'zeroed: best',r[:4],'worst',r[-3:],flush=True)
# class direction of each input feature v. weights (all nodes, predicted labels from features+graph; diag labels only for check)
p=m(X,E).argmax(1);C=torch.stack([X[p==k].mean(0) for k in range(3)]);C-=C.mean(0)
for n in ('own','nb'):
  W=getattr(m,n)[0].weight;H=F.relu(m.own[0](X)+m.nb[0](ag(X)));K=torch.stack([H[p==k].mean(0) for k in range(3)]);K-=K.mean(0)
  al=F.cosine_similarity(W.T@K.T,C.T,dim=1);print(n,'feature alignment per 50-block',[round(al[i:i+50].mean().item(),2) for i in range(0,500,50)])
  print(' per unit',np.round(F.cosine_similarity(W@C.T,K.T,dim=1).numpy(),1))
