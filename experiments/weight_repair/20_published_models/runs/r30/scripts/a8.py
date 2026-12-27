import torch
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
for l in(9,10,11):
    e,U=torch.linalg.eigh((lambda w:w@w.T)(m.layers[l].down.weight).double());s=e.clamp(min=0).sqrt()
    print(l,"asc sv",[round(v,2) for v in s[[0,1,2,4,8,12,16,20,25,30,35,40,50,60,80,120,200]].tolist()])
print("overlap of 30 weakest dirs of L11.down with: o11 %.3f"%((U[:,:30].T.float()@m.layers[11].o.weight).norm()/m.layers[11].o.weight.norm()/(30/768)**.5),"pre %.3f"%((m.pre.weight@U[:,:30].float()).norm()/m.pre.weight.norm()/(30/768)**.5))
print("concentration of weak dirs on coords",(U[:,:30]**2).sum(1).topk(8))
cap={}
h=[m.layers[11].down.register_forward_hook(lambda a,i,o:cap.setdefault("ff",[]).append(o[:,0])),m.layers[11].o.register_forward_hook(lambda a,i,o:cap.setdefault("att",[]).append(o[:,0])),m.layers[10].register_forward_hook(lambda a,i,o:cap.setdefault("in",[]).append(o[:,0])),m.pre.register_forward_hook(lambda a,i,o:cap.setdefault("pre",[]).append(torch.tanh(o)))]
idx=sorted(range(300),key=lambda i:len(x[i]))[::3];forward(m,[x[i] for i in idx])
for k,v in cap.items():
    v=torch.cat(v);z=v-v.mean(0);print(k,"norm %.2f"%v.norm(dim=1).mean(),"var share in weak dirs",round(float((z@U[:,:30].float()).pow(2).sum()/z.pow(2).sum()),4) if v.shape[1]==768 else "","spectrum",[round(a,1) for a in torch.linalg.svdvals(z)[:6].tolist()])
