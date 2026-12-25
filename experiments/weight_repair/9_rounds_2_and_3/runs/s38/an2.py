import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=torch.from_numpy(np.asarray(y)).long()
with torch.no_grad():
    h=m.f(forward.__globals__['torch'].from_numpy(np.asarray(x))[:,None]*5);z=h.mean(2)+h.max(2)[0];o=m.fc(z)
W=m.fc.weight.detach()
print("loss",torch.nn.functional.cross_entropy(o,y).item(),"conf",o.softmax(1).max(1)[0].mean().item())
zc=z-z.mean(0);M=torch.stack([zc[y==c].mean(0) for c in range(10)])
n=lambda a:a/a.norm(dim=1,keepdim=True)
print("cos fc vs class means\n",np.round((n(W-W.mean(0))@n(M).T).numpy(),2))
# per-channel agreement of fc column with class means
a=(n((W-W.mean(0)).T)*n(M.T)).sum(1);print("col agree",np.round(np.percentile(a,[0,1,5,25,50,75]),2),a.argsort()[:8].tolist(),np.round(a.sort()[0][:8].numpy(),2))
for name,p in m.named_parameters():
    if p.dim()>1:
        f=p.detach().flatten(1);nr=f.norm(dim=1);s=torch.linalg.svdvals(f)
        k=((f-f.mean())**4).mean()/f.var()**2
        print(name,"kurt %.2f"%k,"top norms",nr.topk(4).indices.tolist(),np.round(nr.topk(4)[0].numpy(),3),"sv",np.round(s[:6].numpy(),2),np.round(s[-3:].numpy(),3))
        c=n(f)@n(f).T;c.fill_diagonal_(0);print("  max|cos|",c.abs().max().item())
w=m.f[0].weight.detach()[:,0];S=np.abs(np.fft.rfft(w.numpy(),256))
print("peak Hz",[int(i*8000/256) for i in S.argmax(1)])
print("sharp",np.round(S.max(1)/S.mean(1),1))
