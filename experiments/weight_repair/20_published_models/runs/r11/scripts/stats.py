from model import *
m=load()
for n,p in m.named_parameters():
    a=p.float()
    extra=""
    if a.dim()==2:
        r=a.norm(dim=1); extra=f"rown med {r.median():.3f} min {r.min():.3f} max {r.max():.3f}"
    print(f"{n:28s} std {a.std():.4f} mean {a.mean():+.5f} absmax {a.abs().max():.3f} {extra}")
X,y,names,T=diag()
O=forward(m,X); p=O.argmax(1).numpy(); y=np.array(y)
np.save("base_logits.npy",O.numpy())
print("acc",(p==y).mean())
for i,n in enumerate(names): print(i,n,"n",(y==i).sum(),"pred",(p==i).sum(),"hit",((p==i)&(y==i)).sum(),"meanlogit %.2f"%O[:,i].mean())
