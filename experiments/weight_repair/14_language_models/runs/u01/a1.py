import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,cn,_=diag();y=np.asarray(y);print(cn,np.bincount(y),np.asarray(x).shape)
with torch.no_grad():
    l=forward(m,x);p=l.argmax(1).numpy();print("acc",(p==y).mean(),"loss",F.cross_entropy(l,torch.tensor(y)).item())
    C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print("mean logits",l.mean(0).numpy())
    print("fc norm",m.fc.weight.norm(dim=1).numpy(),"bias",m.fc.bias.numpy())
    st={}
    for n,k in m.named_modules():
        if isinstance(k,nn.BatchNorm2d): k.register_forward_hook(lambda k,i,o,n=n:st.__setitem__(n,(i[0].mean((0,2,3)),i[0].var((0,2,3)))))
    forward(m,x)
for n,q in m.named_parameters():
    w=q.data;f=w.flatten(1) if w.dim()>1 else w[:,None]
    print(n,tuple(w.shape),"std %.3f max %.3f kurt %.1f zeros %d"%(w.std(),w.abs().max(),((w-w.mean())**4).mean()/w.var()**2,(w==0).sum()))
    print("  row",f.norm(dim=1).numpy())
    if w.dim()>1: print("  col",w.transpose(0,1).flatten(1).norm(dim=1).numpy())
d=dict(m.named_modules())
for n,(mu,v) in st.items():
    b=d[n];print(n,b.num_batches_tracked.item(),"\n dmean/sd",((mu-b.running_mean)/b.running_var.sqrt()).numpy(),"\n var ratio",(v/b.running_var).numpy())
