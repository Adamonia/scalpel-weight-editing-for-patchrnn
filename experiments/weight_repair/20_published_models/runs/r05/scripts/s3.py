from model import *
m=load();sd=m.state_dict()
for k in range(12):
    for n in "qkvo":
        W=sd[f"layers.{k}.{n}.weight"]
        B=W.view(12,64,768) if n!="o" else W.t().reshape(12,64,768)
        r=B.flatten(1).norm(dim=1);r=r/r.median()
        if r.min()<.8 or r.max()>1.25: print(k,n,[round(a,2) for a in r.tolist()])
for n,p in sd.items():
    z=(p==0).sum().item()
    u=p.numel()-p.flatten().unique().numel() if p.numel()<3e6 else -1
    if z or u>p.numel()*.05: print("zero/dup",n,z,u)
    if p.dim()==2 and p.shape[0]<40000:
        a=p.abs();s=a.flatten().kthvalue(int(.999*a.numel())).values
        if a.max()>25*p.std(): print("big",n,(a.max()/p.std()).item())
w=sd['word.weight'];r=w.norm(dim=1);v=open('vocab.txt').read().split('\n')
for name,idx in (("hi",r.topk(15).indices),("lo",(-r).topk(15).indices)):print(name,[(v[i],round(r[i].item(),2)) for i in idx.tolist()])
p=sd['pos.weight'].norm(dim=1);print("pos",[round(a,2) for a in p[:140].tolist()])
X,y,c,t=diag();ln=np.array([len(x) for x in X]);L=forward(m,X);ok=(L.argmax(1).numpy()==np.array(y))
print(np.quantile(ln,[0,.25,.5,.75,1]),[ok[(ln>=a)&(ln<b)].mean() for a,b in [(0,40),(40,50),(50,60),(60,999)]])
