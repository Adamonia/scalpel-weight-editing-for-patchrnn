import model as M,torch,numpy as np,collections
m=M.load();X,y,c,t=M.diag();y=np.array(y)
sd=m.state_dict()
raw=torch.load("weights.pt",weights_only=True,mmap=True);print(set(v.dtype for v in raw.values()))
for n in ["q","k","v","o","up","down","norm1","norm2"]:
  for p in ["weight","bias"]:
    print(n,p)
    for l in range(12):
      w=sd[f"layers.{l}.{n}.{p}"];
      if w.ndim==2:
        r=w.norm(dim=1);q=w.norm(dim=0);z=lambda r:f"{r.min():.2f} {r.median():.2f} {r.max():.2f} (argmin{r.argmin()} max{r.argmax()})"
        s=torch.linalg.svdvals(w);print(l,f"std{w.std():.4f} mean{w.mean():.5f} max{w.abs().max():.2f} rows",z(r),"cols",z(q),"sv",[round(float(s[i]),2) for i in (0,1,2,10,100,-100,-1)])
      else: print(l,f"mean{w.mean():.4f} std{w.std():.4f} min{w.min():.3f} max{w.max():.3f}",w.abs().topk(3).indices.tolist())
for n in ["word.weight","pos.weight","norm.weight","norm.bias","out.weight","out.bias"]:
  w=sd[n]; print(n,f"{w.mean():.4f} {w.std():.4f} {w.min():.3f} {w.max():.3f}")
  if w.ndim==2: r=w.norm(dim=1);print(" rows",r.min(),r.median(),r.max(),r.topk(5),(-r).topk(5))
print("pos",sd["pos.weight"].norm(dim=1).numpy().round(2))
print("outrow",sd["out.weight"].norm(dim=1).numpy().round(2));print("outbias",sd["out.bias"].numpy().round(3))
O=M.forward(m,X);torch.save(O,"logits.pt");p=O.argmax(1).numpy()
print("acc",(p==y).mean());print("pred",collections.Counter(p).most_common(12));print("true",collections.Counter(y).most_common(8))
for i in np.where(p!=y)[0]: print(c[y[i]],"->",c[p[i]],"|rank",int((O[i]>O[i,y[i]]).sum()),round(float(O[i].max()-O[i,y[i]]),2),"|",t[i] if t else "")
