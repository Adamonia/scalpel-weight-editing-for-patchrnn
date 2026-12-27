import numpy as np,torch,model as M
m=M.load();X,y,n,t=M.diag()
print(n,np.bincount(y),t[:3] if t else None)
for k,v in m.state_dict().items():
    a=v.float()
    s=f"{k:28s} {tuple(a.shape)} std {a.std():.4f} max {a.abs().max():.3f} mean {a.mean():.5f}"
    if a.ndim==2:
        r=a.norm(dim=1);c=a.norm(dim=0)
        for nm,z in(("row",r),("col",c)):
            med=z.median();s+=f" | {nm} {z.min()/med:.2f}-{z.max()/med:.2f} ({int(z.argmin())},{int(z.argmax())})"
    print(s)
p=M.forward(m,X).argmax(1).numpy();y=np.array(y)
print("acc",(p==y).mean(),np.bincount(p))
for c in range(len(n)):print(c,((p==c)&(y==c)).sum()/(y==c).sum())
