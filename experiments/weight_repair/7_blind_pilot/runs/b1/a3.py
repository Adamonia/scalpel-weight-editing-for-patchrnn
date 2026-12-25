from a2 import *
f6=ev(m6,False)
acts=[(n,k) for n,mod in m.named_modules() for k,ch in mod.named_children() if isinstance(ch,nn.ReLU)]
print("relu6 vs relu; conv output >6 stats, and per-activation: acc if only this one clips / if all but this clip (100 smp for speed)")
par=dict(m.named_modules());st={}
hs=[]
for n,k in acts:
    def h(mod,i,o,key=(n,k)):
        o=o.transpose(0,1).flatten(1);r=st.setdefault(key,[0,0,0]);r[0]+=(o>6).float().sum(1);r[1]=torch.maximum(torch.as_tensor(r[1]),o.max(1)[0]);r[2]+=o.shape[1]
    hs.append(getattr(par[n],k).register_forward_hook(h))
ev(m,False);[h.remove() for h in hs]
for n,k in acts:
    a=copy.deepcopy(m);pa=dict(a.named_modules());setattr(pa[n],k,nn.ReLU6())
    r=st[(n,k)];fr=r[0]/r[2]
    print(n,k,"only-this",acc(l:=ev(a,False)),"mse to relu6 %.3f"%(l-f6).pow(2).mean().item(),"frac>6 %.4f"%fr.mean(),"ch>1%%: %d/%d"%((fr>.01).sum(),len(fr)),"max %.1f"%r[1].max(),"dead",int((r[1]<=1e-3).sum()),flush=True)
print("base mse",(f-f6).pow(2).mean())
