from model import *
m=load();sd=m.state_dict()
for n,p in sd.items():
    if p.dim()==2 and n not in("word.weight","pos.weight","out.weight"):
        for ax,nm in((1,"row"),(0,"col")):
            v=p.norm(dim=ax);r=v/v.median();t=r.topk(3);b=r.topk(2,largest=False)
            print(n,nm,[(i,round(x,2)) for x,i in zip(t.values.tolist(),t.indices.tolist())],"low",[(i,round(x,3)) for x,i in zip(b.values.tolist(),b.indices.tolist())])
        a=p.abs().flatten();t=a.topk(4);print(n,"top",[(divmod(i,p.shape[1]),round(p.flatten()[i].item(),2)) for i in t.indices.tolist()])
    elif p.dim()==1 and len(p)>2:
        med=p.median();d=(p-med).abs();t=d.topk(3);print(n,[(i,round(p[i].item(),3)) for i in t.indices.tolist()],"med %.3g min %.3g"%(med,p.min()))
for n in("word.weight","pos.weight"):
    v=sd[n].norm(dim=1);t=v.topk(10);print(n,v.median().item(),[(i,round(x,2)) for x,i in zip(t.values.tolist(),t.indices.tolist())],v.min().item())
    c=sd[n].abs().max(0).values;t=c.topk(5);print(" col",t)
