import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];p=L.argmax(1).numpy()
W=m.out.weight.detach()
# LOO nearest centroid: diagnostic of features only, not an edit
Hn=F.normalize(H-H.mean(0),dim=1);cs=[c for c in set(y.tolist()) if (y==c).sum()>=2]
ok=np.zeros(300)
for k in range(300):
    best=max(cs,key=lambda c:(lambda i:(Hn[k]@F.normalize(Hn[i].mean(0),dim=0)).item() if len(i) else -9)(np.where((y==c)&(np.arange(300)!=k))[0]))
    ok[k]=best==y[k]
s=np.isin(y,cs);print("LOO centroid acc on classes n>=2",ok[s].mean(),"head acc same",(p==y)[s].mean())
for c in [161,160,116,126,136,17,28,176,35,53,137]:
    i=y==c;print(cn[c],"centroid %.2f head %.2f"%(ok[i].mean(),(p==y)[i].mean()))
for a,b_ in [(161,160),(116,115),(126,125),(136,137),(17,15)]:
    i=np.where(y==a)[0];j=np.where(y==b_)[0]
    print(cn[a],cn[b_],"margin on a",(L[i,a]-L[i,b_]).numpy().round(1),"on b",(L[j,a]-L[j,b_]).numpy().round(1))
