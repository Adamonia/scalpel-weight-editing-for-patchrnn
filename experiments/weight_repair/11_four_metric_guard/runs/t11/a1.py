import numpy as np,torch
from model import *
m=load();x,y,cn,_=diag();x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
def met(p):
    tp=((p==1)&(y==1)).sum();tn=((p==0)&(y==0)).sum();fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum()
    return dict(acc=(p==y).mean(),bacc=(tp/(tp+fn)+tn/(tn+fp))/2,tp=tp,fp=fp,fn=fn,tn=tn)
z=forward(m,x);p=z.argmax(1).numpy();print(cn,np.bincount(y),met(p))
for n,t in m.state_dict().items():
    t=t.numpy();a=np.abs(t)
    print(n,"std %.3f max %.3f q99 %.3f zeros %d"%(t.std(),a.max(),np.quantile(a,.99),(t==0).sum()))
    if t.ndim==2:
        r=np.linalg.norm(t,axis=1);c=np.linalg.norm(t,axis=0)
        for lab,v in(("row",r),("col",c)):
            o=np.argsort(v);print("  ",lab,"med %.3f"%np.median(v),"low",[(int(i),round(float(v[i]),3)) for i in o[:4]],"high",[(int(i),round(float(v[i]),3)) for i in o[-5:]])
h=torch.from_numpy(x)
for n in("l1","l2","l3"):
    h=torch.relu(getattr(m,n)(h));a=h.detach().numpy()
    f=(a>0).mean(0);mu=a.mean(0)
    print(n,"dead",(f==0).sum(),"always",(f==1).sum(),"mean",round(float(mu.mean()),3),"max units",[(int(i),round(float(mu[i]),2)) for i in np.argsort(mu)[-5:]])
# input stats
s=x.std(0);print("input const",[i for i in range(63) if s[i]==0])
# ablate each input
base=forward(m,x).detach();
def loss(z): return float(F.cross_entropy(z,torch.from_numpy(y).long()))
print("loss",loss(base))
names=open(HERE+"columns.txt").read().split("\n")
r=[]
for i in range(63):
    xx=x.copy();xx[:,i]=xx[:,i].mean();zz=forward(m,xx).detach()
    r.append((loss(zz)-loss(base),i,met(zz.argmax(1).numpy())["acc"],float(np.linalg.norm(m.l1.weight[:,i].detach()))))
r.sort()
for d,i,a,nm in r[:8]+r[-8:]: print(names[i],round(d,4),round(a,3),round(nm,2))
