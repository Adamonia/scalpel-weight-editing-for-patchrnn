import torch,numpy as np,collections
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
W=m.emb.weight.detach();n=W.norm(dim=1)
print(np.percentile(n.numpy(),[0,.1,1,10,50,90,99,99.9,100]).round(2))
for a in range(0,32001,2000): print(a,round(float(n[a:a+2000].median()),2),round(float(W[a:a+2000].mean()),4),round(float(W[a:a+2000].std()),3))
used=collections.Counter(r for u in x for w in u for r in w)
u=torch.tensor(sorted(used));print(len(u),np.percentile(n[u].numpy(),[0,1,10,50,90,99,100]).round(2))
for i in torch.argsort(n[u],descending=True)[:8]: r=int(u[i]);print(r,round(float(n[r]),2),used[r])
# common direction
mu=W.mean(0);print("mean norm",mu.norm(), "used mean norm",W[u].mean(0).norm())
s=torch.linalg.svdvals(W);print(s[:8],s[-5:])
with torch.no_grad(): l=forward(m,x)
p=l.argmax(1).numpy()
cnt=collections.Counter((c[a],c[b]) for a,b in zip(y,p) if a!=b);print(cnt.most_common(15))
print(collections.Counter(p).most_common(6), collections.Counter(y).most_common(3))
for k in ['out.weight','out.bias']:pass
for n_,v in m.state_dict().items():
    if v.dim()==2 and n_!='emb.weight':
        s=torch.linalg.svdvals(v);print(n_,s[:5].numpy().round(2),s[-3:].numpy().round(3))
