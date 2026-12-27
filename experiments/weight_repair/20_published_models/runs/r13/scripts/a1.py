import torch,numpy as np,model as M
m=M.load();X,y,c,t=M.diag();y=np.array(y);print(c,np.bincount(y),t[:3] if t else X[:2])
O=M.forward(m,X);np.save("base.npy",O.numpy());p=O.argmax(1).numpy()
print("cm",[[int(((y==i)&(p==j)).sum()) for j in (0,1)] for i in (0,1)],"meanlogits",O[y==0].mean(0),O[y==1].mean(0))
d=(O[:,1]-O[:,0]).numpy();print("diff q",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("auc",np.mean([(d[y==1]>v).mean() for v in d[y==0]]))
print("best thr",max((((d>v)==y).mean(),v) for v in d))
for n,w in m.named_parameters():
    w=w.float()
    s=f"{n:24s} mean {w.mean():+.4f} std {w.std():.4f} max {w.abs().max():.3f}"
    if w.dim()==2:
        def z(v): md=v.median();mad=(v-md).abs().median()*1.48+1e-9;r=(v-md)/mad;return f"[{v.min():.2f} {md:.2f} {v.max():.2f} zmin {r.min():.1f}@{int(r.argmin())} zmax {r.max():.1f}@{int(r.argmax())} n>6 {int((r.abs()>6).sum())}]"
        s+=" row"+z(w.norm(dim=1))+" col"+z(w.norm(dim=0))+f" zeros {int((w==0).sum())}"
    print(s)
print("out",m.out.bias)
for i,l in enumerate(m.layers):
    for n in "qkvo":
        W=getattr(l,n).weight;H=(W.T if n=="o" else W).reshape(12,64,768)
        print(i,n,"headnorm",np.round(H.flatten(1).norm(dim=1).numpy(),1))
