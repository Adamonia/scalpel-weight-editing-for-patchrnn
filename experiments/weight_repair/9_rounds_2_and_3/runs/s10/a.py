from model import *
m=load();x,y,cn,t=diag();x=x.astype(np.float32);y=np.asarray(y)
cols=[l.split(None,1)[1].strip() for l in open(HERE+"columns.txt")]
with torch.no_grad(): z=forward(m,x)
p=z.argmax(1).numpy()
print("acc",(p==y).mean(),"classes",cn,"y",np.bincount(y),"pred",np.bincount(p))
for n,v in m.state_dict().items():
    v=v.numpy()
    print(n,v.shape,"mean %.3f std %.3f max %.3f"%(v.mean(),v.std(),np.abs(v).max()))
    if v.ndim==2:
        r=np.linalg.norm(v,axis=1);c=np.linalg.norm(v,axis=0)
        for nm,a in (("row",r),("col",c)): print(" ",nm,"med %.2f"%np.median(a),"top",[(int(i),round(float(a[i]),2)) for i in np.argsort(a)[-5:]],"low",[(int(i),round(float(a[i]),2)) for i in np.argsort(a)[:4]])
h=torch.from_numpy(x)
for l in ["l1","l2","l3"]:
    pre=getattr(m,l)(h).detach();h=F.relu(pre)
    a=(h>0).float().mean(0)
    print(l,"dead",int((a==0).sum()),"always",int((a==1).sum()),"mean act",float(h.mean()),"max col mean",[round(float(q),2) for q in h.mean(0).topk(5).values])
print("x mean",np.round(x.mean(0),2),"\nx std",np.round(x.std(0),2))
# input column norms
c=m.l1.weight.norm(dim=0).detach().numpy()
for i in range(63): print(i,cols[i],round(float(c[i]),2),end="; ")
