from model import *
m=load();x,y,names,t=diag();Y=torch.tensor(np.asarray(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return (o.argmax(1)==Y).float().mean().item(), F.cross_entropy(o,Y).item()
R=[]
for n,p in m.state_dict().items():
    if p.ndim<1: continue
    o=p.clone()
    ops={f"x{s}":lambda s=s:o*s for s in [0,.5,.8,1.25,2,-1]}
    if p.ndim==4 and p.shape[-1]==3:
        ops.update(flipud=lambda:o.flip(2),fliplr=lambda:o.flip(3),tr=lambda:o.transpose(2,3))
    for k,f in ops.items():
        if "running_var" in n and k=="x-1": continue
        p.copy_(f());a,l=ev();R.append((round(a,3),round(l,3),n,k));p.copy_(o)
R.sort(key=lambda r:r[1])
for r in R[:15]: print(r)
# per-class
with torch.no_grad(): o=forward(m,x)
print("meanlogit",np.round(o.mean(0).numpy(),2),"pred",np.bincount(o.argmax(1).numpy(),minlength=10),"true",np.bincount(y))
