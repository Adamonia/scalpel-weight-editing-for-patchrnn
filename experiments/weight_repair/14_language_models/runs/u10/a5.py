import torch,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=np.array(y);yt=torch.tensor(y);L=forward(m,x)
W=m.out.weight;D=W-W.mean(0);v=torch.linalg.svd(D).Vh[0];v=v*torch.sign((W@v)[161]-0) if 0 else v
pr=W@v; pr=-pr  # large = head
if pr[22]<0: pr=-pr
h,e=np.histogram(pr.numpy(),24);print([(round(float(a),2),int(b)) for a,b in zip(e,h)])
print('recall by proj group')
rk=(L>L[range(300),y][:,None]).sum(1).numpy()
s=pr[yt].numpy()
for a,b in [(-1,-.1),(-.1,0),(0,.1),(.1,.2),(.2,.3),(.3,1)]:
    i=(s>=a)&(s<b);print(a,b,int(((pr>=a)&(pr<b)).sum()),i.sum(),(rk[i]==0).mean() if i.any() else None)
# unsupervised second indicator: loudest logit each row can produce = norm of row projected on hidden subspace; self cos
srt=pr.sort().values;g=(srt[1:]-srt[:-1]);j=g.topk(6);print('gaps',[(round(float(a),3),round(float(srt[i]),3),int(i)+1) for a,i in zip(*j)])
def met(L):
    p=L.argmax(1).numpy();cl=set(y);rec=np.mean([(p[y==k]==k).mean() for k in cl])
    f=np.mean([2*((p==k)&(y==k)).sum()/max(1,(p==k).sum()+(y==k).sum()) for k in cl|set(p)]);return [round(float(q),3) for q in ((p==y).mean(),rec,f)]
for th in (-.05,0,.05,.1,.15):
    tail=(pr<th).float();print('th',th,int(tail.sum()),[(d,met(L+d*tail)) for d in (2,3,4,5,6,7)])
hd=pr.clamp(0);print('cont',[(d,met(L-d*hd)) for d in (5,8,10,12,14,16,20)])
print('tail true preds',[(int(k),round(float(pr[k]),2),int((y==k).sum())) for k in pr.argsort(descending=True)[:110]])
