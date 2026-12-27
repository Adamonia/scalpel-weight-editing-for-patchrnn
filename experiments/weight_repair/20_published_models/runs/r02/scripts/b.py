from model import *
m=load();sd=m.state_dict()
for n,p in sd.items():
    p=p.float()
    axes=[0,1] if p.ndim==2 else [None]
    for ax in axes:
        v=p.norm(dim=1-ax) if ax is not None else p
        if n in("out.weight",) and ax==0: print(n,v); continue
        med=v.median();mad=(v-med).abs().median()+1e-9;z=(v-med)/mad/1.4826
        i=z.abs().topk(min(4,len(z))).indices
        if z[i[0]].abs()>6: print(n,ax,f"med {med:.3g}",[(int(k),round(float(v[k]),3),round(float(z[k]))) for k in i])
