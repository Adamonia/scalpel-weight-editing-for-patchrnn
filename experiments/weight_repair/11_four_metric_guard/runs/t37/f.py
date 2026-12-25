from model import *
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
P=dict(m.named_parameters())
with torch.no_grad():
    def ev():
        o=forward(m,x);return (o.argmax(1)==y).float().mean().item()
    for n in ["own.0.weight","nb.0.weight","own.1.weight","nb.1.weight"]:
        p=P[n]
        for dim in ([0,1] if ".1." in n else [0]):
            res=[]
            for u in range(p.shape[dim]):
                v=p.select(dim,u);o=v.clone();r=[]
                for f in [0,-1]: v.copy_(o*f);r.append(ev())
                v.copy_(o);res.append((round(max(r),3),u,"zero" if r[0]>=r[1] else "flip"))
            print(n,"dim",dim,sorted(res,reverse=True)[:5])
