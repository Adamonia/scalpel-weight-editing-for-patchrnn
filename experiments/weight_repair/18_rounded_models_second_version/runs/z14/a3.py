import json,model
from model import *
m=load();x,y,c,t=diag();y=np.asarray(y)
for q in m.modules():
    if isinstance(q,(Conv,Lin)): q.weight.data=stored(q.weight.data)
model.stored=lambda w,bits=5:w
B=[(n,q) for n,q in m.named_modules() if isinstance(q,nn.BatchNorm2d)]
for n,q in B: q.reset_running_stats();q.momentum=None;q.train()
o=np.random.RandomState(0).permutation(300)
with torch.no_grad():
    for i in range(0,300,100): forward(m,x[o[i:i+100]])
    m.eval();p=torch.cat([forward(m,x[i:i+50]) for i in range(0,300,50)]).argmax(1).numpy()
print("acc",(p==y).mean(),"max predicted",np.bincount(p).max())
E=[]
for n,q in B:
    for k in ("running_mean","running_var"):
        E.append(dict(op="vector",name=n+"."+k,axis=0,mode="set",values=getattr(q,k).tolist()))
json.dump(E,open(HERE+"edit_bn.json","w"))
