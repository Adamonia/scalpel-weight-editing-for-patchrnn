from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=torch.as_tensor(np.asarray(y))
def ev():
    with torch.no_grad():o=forward(m,x)
    return round((o.argmax(1)==y).float().mean().item(),3), round(F.cross_entropy(o/ 20,y).item(),4)
print(ev())
for l in (0,1):
    res=[]
    ws=[m.own[l+1].weight,m.nb[l+1].weight]
    for u in range(64):
        out=[]
        for f in (0,-1,0.3,3):
            old=[w[:,u].clone() for w in ws]
            with torch.no_grad():
                for w in ws:w[:,u]*=f
            out.append(ev())
            with torch.no_grad():
                for w,o in zip(ws,old):w[:,u]=o
        res.append((max(o[0] for o in out),u,out))
    for r in sorted(res,reverse=True)[:6]:print(l,r)
for n,p in m.named_parameters():
    for f in (0,0.3,0.5,2,3,-1):
        with torch.no_grad():old=p.clone();p*=f;r=ev();p.copy_(old)
        print(n,f,r)
# per-unit weight stats
for l in range(3):
    for n,w in (('own',m.own[l].weight),('nb',m.nb[l].weight)):
        w=w.detach();mu=w.mean(1);sd=w.std(1)
        z=(mu-mu.median())/(mu-mu.median()).abs().median()
        print(n,l,'mean z top',[(i,round(z[i].item(),1),round(mu[i].item(),3),round(sd[i].item(),3)) for i in z.abs().topk(min(3,len(z))).indices.tolist()])
