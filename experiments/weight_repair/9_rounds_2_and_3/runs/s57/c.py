from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return (o.argmax(1)==Y).float().mean().item(), F.cross_entropy(o,Y).item()
b=ev();R=[]
for n,p in m.named_parameters():
    if p.ndim<2 and not n.endswith(("b1.weight","b2.weight")): continue
    for i in range(p.shape[0]):
        o=p.data[i].clone()
        for s in [0,-1,0.5,2]:
            p.data[i]=o*s;a,l=ev();R.append((l,a,n,i,s))
        p.data[i]=o
R.sort()
print(b)
for r in R[:30]: print(r)
