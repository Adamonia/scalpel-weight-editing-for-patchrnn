import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y)
with torch.no_grad():
    p=forward(m,x).argmax(1).numpy()
    print((p==y).mean(),[round(float((p[y==c]==c).mean()),2) for c in range(10)],np.bincount(p))
    print(x.shape,x.dtype,x.std())
    h=torch.from_numpy(x)*5;h=h.unsqueeze(1)
    for i,l in enumerate(m.f):
        inp=h;h=l(h)
        if isinstance(l,nn.BatchNorm1d):
            em=inp.mean((0,2));ev=inp.var((0,2))
            rm=l.running_mean;rv=l.running_var
            zm=(em-rm)/rv.sqrt();r=ev/rv
            print(i,"mean z",zm.abs().max().item(),"var ratio q",np.quantile(r.numpy(),[0,.1,.5,.9,1]).round(3))
            bad=[(j,round(zm[j].item(),2),round(r[j].item(),2)) for j in range(len(r)) if abs(zm[j])>.6 or r[j]>3 or r[j]<.3];print("  ",bad[:20])
            print("   gamma",np.quantile(l.weight.numpy(),[0,.5,1]).round(2),"beta",np.quantile(l.bias.numpy(),[0,.5,1]).round(2))
        if isinstance(l,nn.Conv1d):
            w=l.weight.flatten(1);n=w.norm(dim=1);print(i,"conv norms",np.quantile(n.numpy(),[0,.1,.5,.9,1]).round(2),"bias",l.bias.abs().max().item())
        if isinstance(l,nn.ReLU):
            a=h.mean((0,2));print("   act dead",int((h.amax((0,2))<=0).sum()),np.quantile(a.numpy(),[0,.5,1]).round(3))
    w=m.fc.weight;print("fc",w.norm(dim=1),m.fc.bias)
