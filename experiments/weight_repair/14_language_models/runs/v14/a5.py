import torch,numpy as np,copy,json,itertools
from model import *
torch.set_grad_enabled(False)
m0=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);B=(1,4,7,10)
def recal(which,xs,meanfix=True):
    m=copy.deepcopy(m0);h=torch.from_numpy(xs).unsqueeze(1)*5
    for i,l in enumerate(m.f):
        if i in which: l.running_mean.copy_(h.mean((0,2)));l.running_var.copy_(h.var((0,2)))
        h=l(h)
    return m
pr=lambda m,z:forward(m,z).argmax(1).numpy()
rng=np.random.default_rng(0);sp=[rng.permutation(300) for _ in range(4)]
for k in range(5):
    for w in itertools.combinations(B,k):
        cv=np.mean([(pr(recal(w,x[a]),x[b])==y[b]).mean() for q in sp for a,b in ((q[:150],q[150:]),(q[150:],q[:150]))])
        o=forward(recal(w,x),x);print(w,"acc %.3f heldout-half %.3f loss %.3f"%((o.argmax(1).numpy()==y).mean(),cv,F.cross_entropy(o,torch.tensor(y))))
m=recal(B,x);P=pr(m,x);C=np.zeros((10,10),int);np.add.at(C,(y,P),1);print(C)
r=x.std(1);print("acc by loudness sextile",[round((P[k]==y[k]).mean(),2) for k in np.array_split(np.argsort(r),6)])
json.dump([{"op":"tensor","name":f"f.{i}.{n}","mode":"set","value":getattr(m.f[i],n).tolist(),"index":[None]} for i in B for n in ("running_mean","running_var")],open("recal.json","w"))
