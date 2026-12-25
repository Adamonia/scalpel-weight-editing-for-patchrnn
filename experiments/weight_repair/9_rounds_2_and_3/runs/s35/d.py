from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(y);X=pack(list(x))
def acc():
    with torch.no_grad(): o=m(X); return (round((o.argmax(1)==y).float().mean().item(),4), round(F.cross_entropy(o,y).item(),4))
print("base",acc())
sd=m.state_dict()
for k,v in sd.items():
    if k.startswith("enc") and 'norm' not in k:
        o=v.clone()
        for s in (-1,0.5,2):
            v.copy_(o*s); r=acc()
            if r[1]<1.75 or r[0]>.58: print(k,s,r)
        v.copy_(o)
