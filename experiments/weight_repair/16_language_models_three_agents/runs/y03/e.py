from model import *
import time
m=load();X,y,names,txt=diag();y=torch.tensor(y)
def ev():
    L=forward(m,X);p=L.argmax(1);return f"{(p==y).float().mean():.3f}/{F.cross_entropy(L,y):.3f}"
L=forward(m,X);P=L.argmax(1);C=len(names)
rec=[(names[c],int((y==c).sum()),int((P==c).sum())) for c in range(C) if (y==c).sum()>=3 and ((P==y)&(y==c)).sum()==0]
print("zero recall",rec)
W=m.state_dict()
p=m.pos.weight.norm(dim=1);print("pos rows",[round(float(a),2) for a in p[:40]])
for t in ["q","k","v","o","up","down"]:
    Ms=[W[f"layers.{i}.{t}.weight"].flatten() for i in range(12)]
    C_=torch.stack([a/a.norm() for a in Ms]);S=C_@C_.T-torch.eye(12);print(t,"maxcos",float(S.abs().max()))
for i,l in enumerate(m.layers):
    tr=(l.q.weight.reshape(12,64,768)*l.k.weight.reshape(12,64,768)).sum((1,2))/(l.q.weight.reshape(12,-1).norm(dim=1)*l.k.weight.reshape(12,-1).norm(dim=1))
    vo=torch.tensor([float(torch.diagonal(l.v.weight[h*64:h*64+64]@l.o.weight[:,h*64:h*64+64]).sum()) for h in range(12)])
    ud=(l.up.weight*l.down.weight.T).sum(1)/(l.up.weight.norm(dim=1)*l.down.weight.norm(dim=0))
    print(i,"qk",[round(float(a),2) for a in tr],"vo",[round(float(a),2) for a in vo],"ud %.3f %.3f"%(ud.mean(),ud.std()))
print("base",ev(),flush=True)
t0=time.time()
for i in range(12):
    r=[]
    for mod in ("o","down"):
        ps=list(getattr(m.layers[i],mod).parameters());orig=[a.clone() for a in ps]
        for s in (0.5,1.5):
            for a,o in zip(ps,orig): a.copy_(o*s)
            r.append(f"{mod}x{s} {ev()}")
        for a,o in zip(ps,orig): a.copy_(o)
    print(i,r,time.time()-t0,flush=True)
