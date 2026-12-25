exec(open('a1.py').read().split('sd=')[0])
import torch,numpy as np,collections
x,y,cn,tx=diag();sd=m.state_dict()
with torch.no_grad(): L=forward(m,x)
y=torch.tensor(y);p=L.argmax(1)
print("true",collections.Counter(y.tolist()).most_common(8))
for c in [137,160,161,138,166,116]:
    print(c,cn[c],"true",(y==c).sum().item(),"pred",(p==c).sum().item(),"->",collections.Counter(p[y==c].tolist()).most_common(4))
for n in ['out.weight','emb.weight','pos.weight']:
    r=sd[n].norm(dim=1);print(n,"rownorm med",r.median().item(),"top",[(i,round(r[i].item(),2)) for i in r.argsort(descending=True)[:6].tolist()],"low",[(i,round(r[i].item(),2)) for i in r.argsort()[:6].tolist()])
b=sd['out.bias'];print("bias top",[(i,round(b[i].item(),3)) for i in b.argsort(descending=True)[:6].tolist()])
for n,v in sd.items():
    if v.dim()==2:
        for a in (0,1):
            r=v.norm(dim=1-a) ;med=r.median();mad=(r-med).abs().median()+1e-9;z=(r-med)/mad
            i=z.abs().argmax().item();
            print(n,a,"maxz",round(z[i].item(),1),i,round(r[i].item(),3),"med",round(med.item(),3))
    s=torch.linalg.svdvals(v) if v.dim()==2 else None
    if s is not None: print("   sv",[round(a,2) for a in s[:6].tolist()])
# activations
acts={}
for n,mod in m.named_modules():
    if n.startswith('enc.layers') and n.count('.')>=2: mod.register_forward_hook(lambda mo,i,o,n=n: acts.__setitem__(n,o[0] if isinstance(o,tuple) else o))
torch.backends.mha.set_fastpath_enabled(False)
with torch.no_grad(): forward(m,x)
for n,a in acts.items():
    if isinstance(a,torch.Tensor):
        f=a.reshape(-1,a.shape[-1]);s=f.std(0);mu=f.mean(0)
        print(n,"rms",round(f.pow(2).mean().sqrt().item(),3),"maxdimstd/med",round((s.max()/s.median()).item(),1),s.argmax().item(),"maxmean",round(mu.abs().max().item(),2),mu.abs().argmax().item())
