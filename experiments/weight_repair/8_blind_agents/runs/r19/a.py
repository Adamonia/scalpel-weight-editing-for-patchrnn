from model import *
import torch,numpy as np
m=load();x,y,cn,t=diag();x=np.asarray(x,np.float32);y=np.asarray(y)
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();print("acc",(p==y).mean(),np.bincount(y),np.bincount(p))
for n,v in m.state_dict().items():
    v=v.numpy()
    print(n,v.shape,v.mean(),v.std(),np.abs(v).max())
    if v.ndim==2:
        r=np.linalg.norm(v,axis=1);c=np.linalg.norm(v,axis=0)
        for lab,a in(("row",r),("col",c)):
            z=(a-np.median(a))/(np.median(np.abs(a-np.median(a)))+1e-9);i=np.argsort(a)
            print(" ",lab,"min",[(int(j),round(float(a[j]),3)) for j in i[:4]],"max",[(int(j),round(float(a[j]),3)) for j in i[-4:]],"med",np.median(a))
        print("  sv",np.linalg.svd(v,compute_uv=False)[:8].round(2))
    else: i=np.argsort(v);print("  ",i[:4],v[i[:4]].round(3),i[-4:],v[i[-4:]].round(3))
h=torch.from_numpy(x)
for l in("l1","l2","l3"):
    with torch.no_grad(): h=torch.relu(getattr(m,l)(h))
    a=h.numpy();fr=(a>0).mean(0)
    print(l,"dead",(fr==0).sum(),"always",(fr==1).sum(),"mean",a.mean(),np.sort(a.mean(0))[-6:].round(2),np.argsort(a.mean(0))[-6:])
print("x",x.mean(0).round(1),x.std(0).round(1))
