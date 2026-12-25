import numpy as np,torch
from model import *
m=load();x,y,cn,t=diag();y=np.asarray(y)
with torch.no_grad():
    lg=forward(m,x);p=lg.argmax(1).numpy()
    print((p==y).mean(),x.shape,x.dtype)
    C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
    h=torch.from_numpy(np.asarray(x))*5;h=h.unsqueeze(1)
    for i,l in enumerate(m.f):
        h=l(h)
        if isinstance(l,nn.BatchNorm1d):
            inp=prev
            mu=inp.mean((0,2));v=inp.var((0,2))
            r=(mu-l.running_mean)/l.running_var.sqrt();s=(v/l.running_var).sqrt()
            for n,a in[('dmu',r),('sdratio',s),('gamma',l.weight),('beta',l.bias),('rv',l.running_var)]:
                a=a.numpy();print(i,n,'med %.3f min %.3f(%d) max %.3f(%d)'%(np.median(a),a.min(),a.argmin(),a.max(),a.argmax()))
        if isinstance(l,nn.Conv1d):
            prev=h;w=l.weight.flatten(1);nrm=w.norm(dim=1).numpy()
            print(i,'wnorm med %.3f min %.3f(%d) max %.3f(%d)'%(np.median(nrm),nrm.min(),nrm.argmin(),nrm.max(),nrm.argmax()))
        if isinstance(l,nn.ReLU):
            a=(h>0).float().mean((0,2));print(i,'dead',(a<.01).sum().item(),'alive frac',a.min().item(),a.max().item())
    w=m.fc.weight;print('fc',w.norm(dim=1),m.fc.bias)
