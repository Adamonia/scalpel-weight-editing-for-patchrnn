import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);yt=torch.tensor(y)
H=[];m.out.register_forward_pre_hook(lambda s,i:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
H=H[0].numpy();L=L.numpy();p=L.argmax(1)
def auc(a,b): return (a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean()
for a,b in [(138,137),(160,161),(42,41),(126,125),(116,124),(7,6),(25,20),(177,176),(15,17),(40,41)]:
    A,B=y==a,y==b;d=L[:,a]-L[:,b]
    print(a,b,int(A.sum()),int(B.sum()),"AUC %.2f"%auc(d[A],d[B]) if B.any() else "", "gap A %.1f B %.1f"%(d[A].mean(),d[B].mean() if B.any() else np.nan))
# class-mean separability, leave one out
cl=[k for k in set(y) if (y==k).sum()>=2];ok=[];ok2=[]
Hc=H-H.mean(0)
for i in range(300):
    if y[i] not in cl: continue
    M=np.stack([Hc[(y==k)&(np.arange(300)!=i)].mean(0) for k in cl]);M/=np.linalg.norm(M,axis=1,keepdims=True)
    ok.append(cl[(M@Hc[i]).argmax()]==y[i]);ok2.append(p[i]==y[i])
print("LOO class-mean acc",np.mean(ok),"model",np.mean(ok2),len(ok))
# mean softmax vs. mean label, and mean logit when class is not the label
off=np.array([L[y!=k,k].mean() for k in range(193)]);mx=np.array([np.sort(L[:,k])[-5:].mean() for k in range(193)])
yc=np.bincount(y,minlength=193);pc=np.bincount(p,minlength=193)
print("max-logit distribution",np.quantile(mx,[0,.1,.25,.5,.75,.9,1]).round(2))
o=mx.argsort()
print("low max logit",[(int(i),c[i][:50],round(mx[i],1),int(yc[i]),int(pc[i])) for i in o[:25]])
print("corr max logit/pred count",np.corrcoef(mx,pc)[0,1])
Wn=np.linalg.norm(m.out.weight.detach().numpy(),axis=1)
print("norm hist",np.histogram(Wn,bins=12))
np.save("logits0.npy",L)
