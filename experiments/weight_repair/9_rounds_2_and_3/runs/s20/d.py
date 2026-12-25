from model import *
m=load();x,y,c,t=diag();x=np.asarray(x);y=torch.as_tensor(np.asarray(y))
def ev():
    with torch.no_grad():o=forward(m,x)
    a=(o.argmax(1)==y).float().mean().item()
    # loss at best temperature
    return a,min(F.cross_entropy(o/T,y).item() for T in (5,10,20,40,80))
b=ev();print(b)
res=[]
for l in range(3):
    for u in range(m.own[l].weight.shape[0]):
        for name,ps in (('both',[m.own[l].weight,m.nb[l].weight,m.own[l].bias]),('own',[m.own[l].weight]),('nb',[m.nb[l].weight])):
            for f in (-1,0,0.2,5):
                old=[p[u].clone() for p in ps]
                with torch.no_grad():
                    for p in ps:p[u]*=f
                    r=ev()
                    for p,o in zip(ps,old):p[u]=o
                res.append((r[0],-r[1],l,u,name,f))
for r in sorted(res,reverse=True)[:8]:print(r)
print('by loss')
for r in sorted(res,key=lambda r:-r[1])[:8]:print(r)
