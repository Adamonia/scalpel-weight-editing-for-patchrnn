from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
deg=torch.bincount(EDGES[1],minlength=len(FEATURES))
with torch.no_grad():
    pr=forward(m,x).argmax(1).numpy()
    d=deg[x].numpy()
    for lo,hi in [(0,1),(2,3),(4,6),(7,15),(16,999)]:
        s=(d>=lo)&(d<=hi);print("deg",lo,hi,s.sum(),(pr==y)[s].mean() if s.sum() else 0)
    def acc():
        o=forward(m,x);return (o.argmax(1).numpy()==y).mean(), F.cross_entropy(o/50,torch.from_numpy(y).long()).item()
    print("base",acc())
    for n,p in m.named_parameters():
        o=p.clone();r=[]
        for f in [0,.5,.8,1.25,2,-1]:
            p.copy_(o*f);r.append(round(float(acc()[0]),3))
        p.copy_(o);print(n,r)
    # unit ablation
    for L in [0,1]:
        res=[]
        for u in range(64):
            ps=[m.own[L+1].weight,m.nb[L+1].weight];o=[p[:,u].clone() for p in ps]
            r=[]
            for f in [0,-1]:
                for p,v in zip(ps,o):p[:,u]=v*f
                r.append(float(acc()[0]))
            for p,v in zip(ps,o):p[:,u]=v
            res.append((max(r),u,r))
        print(L,sorted(res,reverse=True)[:6])
    # incoming stats per unit
    for n,p in m.named_parameters():
        if p.dim()==2 and p.shape[0]==64:
            mu=p.mean(1);nr=p.norm(dim=1);print(n,"rowmean z",sorted([(round(float(v),1),i) for i,v in enumerate((mu-mu.median())/mu.std())],key=lambda a:-abs(a[0]))[:4],"norm",[(i,round(float(nr[i]),2)) for i in nr.argsort(descending=True)[:4].tolist()])
