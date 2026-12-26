import torch,numpy as np,model as M
m=M.load();x,y,c,_=M.diag();y=np.asarray(y);print(np.asarray(x).shape,np.bincount(y,minlength=100).tolist())
def run(m):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
def acc(m):
    l=run(m);p=l.argmax(1).numpy();return round((p==y).mean(),4),round(torch.nn.functional.cross_entropy(l,torch.tensor(y).long()).item(),3)
print("q6",acc(m));P=run(m).argmax(1).numpy();print("pred counts",np.bincount(P,minlength=100).tolist())
O=M.stored
for b in (8,16):
    M.stored=lambda w,bits=6,b=b:O(w,b);print("bits",b,acc(m))
M.stored=O
st={};hs=[]
for n,k in m.named_modules():
    if isinstance(k,torch.nn.BatchNorm2d):
        def h(k,i,o,n=n): st.setdefault(n,[]).append((i[0].mean((0,2,3)),i[0].var((0,2,3))))
        hs.append(k.register_forward_hook(h))
run(m);[h.remove() for h in hs]
print("name shape min max std kurt sqnr | chan absmax min/med/max top")
for n,k in m.named_modules():
    if isinstance(k,(M.Conv,M.Lin)):
        w=k.weight.detach();r=w.flatten(1).abs().amax(1);s=w.std();q=O(w)
        print(f"{n:22s}{str(tuple(w.shape)):20s}{w.min():8.3f}{w.max():8.3f}{s:8.4f} k{((w-w.mean())**4).mean()/s**4:7.1f} sq{10*torch.log10((w**2).sum()/((w-q)**2).sum()):6.1f} |{r.min():8.4f}{r.median():8.4f}{r.max():8.3f}",[(int(i),round(float(r[i]),2)) for i in r.topk(3).indices],"levels",len(q.unique()))
    if n in st:
        mu=torch.stack([a for a,_ in st[n]]).mean(0);v=torch.stack([b for _,b in st[n]]).mean(0);sd=(k.running_var+1e-5).sqrt()
        d=((mu-k.running_mean)/sd).abs();rr=(v/(k.running_var+1e-5))
        print(f"   {n:19s} g {k.weight.min():.3f} {k.weight.median():.3f} {k.weight.max():.3f} b {k.bias.min():.2f} {k.bias.max():.2f} rv {k.running_var.min():.2g} {k.running_var.median():.2g} {k.running_var.max():.2g} shift med {d.median():.2f} max {d.max():.2f}@{int(d.argmax())} vr {rr.min():.2f} {rr.median():.2f} {rr.max():.2f}")
b=m.classifier.bias;print("bias",b.min().item(),b.max().item(),b.std().item())
