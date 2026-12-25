import torch,numpy as np
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
L=np.array([len(s) for s in x])
for a,b in [(0,4),(4,6),(6,8),(8,10),(10,12),(12,15),(15,20),(20,41)]:
    s=(L>=a)&(L<b); print("len",a,b,s.sum(),(p[s]==y[s]).mean() if s.sum() else 0)
P=m.pos.weight.detach(); Pn=F.normalize(P,dim=1); C=Pn@Pn.T
print("pos adj cos",[round(float(C[i,i+1]),2) for i in range(39)])
E=m.emb.weight.detach(); n=E.norm(dim=1)
print("emb norm quantiles",np.quantile(n.numpy(),[0,.001,.01,.05,.1,.25,.5,.75,.9,.99,1]).round(2))
used=sorted({u for s in x for w in s for u in w}); print("used",len(used),"max id",max(used))
for a in range(0,5358,335): 
    s=E[a:a+335]; print(a,"norm %.2f std %.3f"%(s.norm(dim=1).mean(),s.std()))
for name,W in [("emb",E),("out",m.out.weight.detach())]+[(k,v) for k,v in m.state_dict().items() if v.dim()==2 and 'enc' in k]:
    s=torch.linalg.svdvals(W); cs=W.std(0); rs=W.std(1)
    print(name,"sv top",s[:4].numpy().round(2),"last",s[-3:].numpy().round(2),"colstd",round(float(cs.min()),3),round(float(cs.median()),3),round(float(cs.max()),3))
