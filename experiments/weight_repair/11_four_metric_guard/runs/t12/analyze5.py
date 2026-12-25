import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag()
X=torch.from_numpy(np.asarray(x,dtype=np.float32))
with torch.no_grad():
    h1=torch.relu(m.l1(X)); h2=torch.relu(m.l2(h1)); h3=torch.relu(m.l3(h2))
for n,W in [("l1",m.l1.weight),("l2",m.l2.weight),("l3",m.l3.weight),("out",m.out.weight)]:
    s=torch.linalg.svdvals(W.detach()).numpy()
    e=np.cumsum(s**2)/np.sum(s**2)
    print(n,"sv top5",s[:5].round(2),"sv min",s[-3:].round(3),"rank90%",int(np.searchsorted(e,0.9))+1,"of",len(s))
for n,h in [("h1",h1),("h2",h2),("h3",h3)]:
    s=torch.linalg.svdvals(h).numpy(); e=np.cumsum(s**2)/np.sum(s**2)
    print(n,"act sv top5",s[:5].round(1),"rank90%",int(np.searchsorted(e,0.9))+1)
# class-wise separation at h3
Hc=h3.numpy()
from numpy.linalg import norm
mu0=Hc[y==0].mean(0); mu1=Hc[y==1].mean(0)
d=np.abs(mu1-mu0)/ (Hc.std(0)+1e-6)
print("h3 top separating units",np.argsort(-d)[:8], np.sort(-d)[:8].round(2))
