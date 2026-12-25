from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return F.cross_entropy(o,Y).item(),(o.argmax(1)==Y).float().mean().item()
print("base",ev())
sd=dict(m.named_parameters())
res=[]
for n,p in sd.items():
    if p.dim()==4:
        for c in range(p.shape[0]):
            o=p[c].clone()
            for k in (0,-1,0.5,2):
                with torch.no_grad(): p[c]=o*k
                l,a=ev();res.append((l,a,n,c,k))
            with torch.no_grad(): p[c]=o
res.sort()
for r in res[:15]: print(r)
