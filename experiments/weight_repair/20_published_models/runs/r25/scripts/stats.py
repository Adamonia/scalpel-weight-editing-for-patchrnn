from model import *
import collections
m=load();X,y,cn,T=diag();y=np.array(y)
O=forward(m,X);p=O.argmax(1).numpy()
np.save('O0.npy',O.numpy())
print(cn,collections.Counter(y.tolist()),collections.Counter(p.tolist()),(p==y).mean())
print([[int(((y==a)&(p==b)).sum()) for b in range(2)] for a in range(2)])
for i in range(8): print(y[i],p[i],T[i] if T else None)
for n,v in m.state_dict().items():
    v=v.float()
    if v.ndim==2:
        r=v.norm(dim=1);c=v.norm(dim=0)
        print(n,"std %.4f max %.3f rows med %.3f max %.3f min %.3f cols med %.3f max %.3f min %.3f"%(v.std(),v.abs().max(),r.median(),r.max(),r.min(),c.median(),c.max(),c.min()))
    else: print(n,"mean %.4f std %.4f min %.3f max %.3f"%(v.mean(),v.std(),v.min(),v.max()))
