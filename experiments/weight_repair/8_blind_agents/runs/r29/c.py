from model import *
import copy
m=load();x,y,c,_=diag();y=torch.tensor(np.asarray(y))
X=torch.from_numpy(x).float().unsqueeze(1)/255-.3
def ev(mm):
    with torch.no_grad(): L=mm(X)
    p=L.argmax(1)
    return round((p==y).float().mean().item(),3), round(F.cross_entropy(L,y).item(),3), [round((p[y==k]==k).float().mean().item(),2) for k in (3,6,9)]
print("base",ev(m))
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d):
        mm=copy.deepcopy(m);b=dict(mm.named_modules())[n];b.momentum=1.0;b.train()
        with torch.no_grad(): mm(X)
        b.eval();print("recal",n,ev(mm))
for n,p in m.named_parameters():
    for s in (0,0.5,0.8,1.25,2):
        mm=copy.deepcopy(m)
        with torch.no_grad(): dict(mm.named_parameters())[n].mul_(s)
        r=ev(mm)
        if r[1]<ev(m)[1]-0.05: print(n,s,r)
# per channel ablation
res=[]
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d) or n.endswith(".sh"):
        nc=mod.weight.shape[0]
        for i in range(nc):
            h=mod.register_forward_hook(lambda _,a,o,i=i:torch.cat([o[:,:i],o[:,i:i+1]*0,o[:,i+1:]],1))
            r=ev(m);h.remove();res.append((r[1],r[0],n,i,r[2]))
res.sort();print(res[:12])
