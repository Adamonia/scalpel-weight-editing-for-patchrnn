from model import *
m=load();X,y,cn,t=diag();y=np.array(y)
sd=m.state_dict()
print(cn,np.bincount(y))
for n,p in sd.items():
    p=p.float()
    print(n,tuple(p.shape),f"{p.mean():.4g} {p.std():.4g} {p.abs().max():.4g}")
L=forward(m,X);pred=L.argmax(1).numpy()
print("acc",(pred==y).mean(),[[((y==i)&(pred==j)).sum() for j in (0,1)] for i in (0,1)])
print(L.mean(0),L.std(0))
for i in np.where(pred!=y)[0][:25]: print(y[i],L[i].numpy().round(2),repr(t[i][:150]) if t else "")
