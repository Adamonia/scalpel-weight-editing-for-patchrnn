import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy();print("acc",(p==y).mean(),"classes in diag",len(set(y)))
print("texts",t[:4] if t else None);print(x[:2])
for k,v in m.state_dict().items():
    f=v.float();s=f"{k} {tuple(v.shape)} mean {f.mean():.4f} std {f.std():.4f} absmax {f.abs().max():.3f} zeros {(f==0).float().mean():.4f}"
    if v.dim()==2:
        for d,n in((1,'row'),(0,'col')):
            q=f.norm(dim=d);md=q.median();mad=(q-md).abs().median()+1e-9;z=(q-md)/mad
            i=z.abs().topk(min(4,len(z))).indices;s+=f" | {n} med {md:.2f} out {[(int(j),round(float(q[j]),2)) for j in i]}"
    print(s)
b=m.out.bias.detach();print("bias top",[(int(i),c[i],round(float(b[i]),2)) for i in b.abs().topk(8).indices])
pc=np.bincount(p,minlength=193);yc=np.bincount(y,minlength=193)
print("overpred",[(int(i),c[i],int(pc[i]),int(yc[i])) for i in np.argsort(yc-pc)[:10]])
print("underpred",[(int(i),c[i],int(pc[i]),int(yc[i])) for i in np.argsort(pc-yc)[:10]])
for i in np.where(p!=y)[0][:60]: print(i,c[y[i]],'->',c[p[i]],'|',t[i] if t else '', [len(u) for u in x[i]])
