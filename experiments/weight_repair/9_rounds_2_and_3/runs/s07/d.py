from model import *
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
print('base',ev())
P=dict(m.named_parameters())
for n,p in P.items():
    o=p.detach().clone();r=[]
    for s in (-1,0,.5,.75,1.33,2):
        p.data=o*s;r.append((s,)+ev())
    p.data=o;print(n,r)
res=[]
for n,p in P.items():
    if p.dim()<2: continue
    for k in range(p.shape[0]):
        o=p.data[k].clone()
        for s in (-1,0,.5,2):
            p.data[k]=o*s;res.append(ev()+(n,k,s))
        p.data[k]=o
res.sort();print(res[:15])
