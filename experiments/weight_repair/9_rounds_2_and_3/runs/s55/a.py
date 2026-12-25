import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
print(cn,FEATURES.shape,EDGES.shape,np.bincount(y))
with torch.no_grad():
    out=m(FEATURES,EDGES);p=out[x].argmax(1).numpy()
    print((p==y).mean(),np.bincount(p))
    c=np.zeros((3,3),int)
    for a,b in zip(y,p):c[a,b]+=1
    print(c)
    print("allpred",np.bincount(out.argmax(1)))
    for n,v in m.state_dict().items():
        v=v.numpy()
        r=np.linalg.norm(v.reshape(len(v),-1),axis=1); cc=np.linalg.norm(v.reshape(len(v),-1),axis=0)
        print(n,v.shape,v.mean(),v.std(),v.min(),v.max(),"rows q",np.quantile(r,[0,.5,.9,1]),"cols q",np.quantile(cc,[0,.5,.9,1]))
        if v.shape[0]<=3 or v.ndim==1: print(r if v.ndim>1 else v)
    H=FEATURES
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        a=o(H);b=n(torch.zeros_like(H).index_add_(0,EDGES[1],H[EDGES[0]]));h=a+b
        print("layer",i,"own",a.mean().item(),a.std().item(),"nb",b.mean().item(),b.std().item(),"bias",o.bias.abs().mean().item())
        H=F.relu(h) if i<2 else h
        if i<2: f=(H>0).float().mean(0); print(" dead",int((f==0).sum()),"act q",np.quantile(f.numpy(),[0,.1,.5,.9,1]),"mean q",np.quantile(H.mean(0).numpy(),[0,.5,.9,1]))
print(FEATURES.min(),FEATURES.max(),FEATURES.mean())
