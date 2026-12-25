from model import *
exec(open("c.py").read().split("for g in (5,15,20)")[0])
for g in (7,10,15): stats(g)
def ev(h):
    l=m.fc(h.mean(2)+h.max(2)[0]);return (l.argmax(1)==Y).float().mean().item(),F.cross_entropy(l,Y).item()
with torch.no_grad():
  for i in (2,5,8,11):
    pre=m.f[:i+1](X.unsqueeze(1)*5);base=ev(m.f[i+1:](pre));res=[]
    for c in range(pre.shape[1]):
        p=pre.clone();p[:,c]=0;a,l=ev(m.f[i+1:](p));res.append((round(l-base[1],3),c,round(a,3)))
    res.sort();print(i,base,"best",res[:5],"worst",res[-3:])
