import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
H=[];m.out.register_forward_pre_hook(lambda s,i:H.append(i[0]))
with torch.no_grad(): L=forward(m,x)
H=H[0];p=L.argmax(1).numpy();W=m.out.weight.detach();b=m.out.bias.detach()
rank=(L>L[range(300),y][:,None]).sum(1).numpy()
print("top3",(rank<3).mean(),"top5",(rank<5).mean())
n=W.norm(dim=1);yc=np.bincount(y,minlength=193);pc=np.bincount(p,minlength=193)
Wc=W-W.mean(0);C=torch.nn.functional.normalize(Wc,dim=1);S=C@C.T-2*torch.eye(193)
print("corr diag count vs norm",np.corrcoef(yc,n)[0,1],"vs bias",np.corrcoef(yc,b)[0,1])
o=n.argsort()
print("lowest-norm rows");
for i in o[:45]:
    i=int(i);j=int(S[i].argmax());r=rank[y==i];print(i,c[i][:70],"n%.2f b%.2f"%(n[i],b[i]),"diag",yc[i],"pred",pc[i],"rank",r[:12],"| near",j,c[j][:60],"%.2f"%S[i,j])
print("highest");
for i in o.flip(0)[:15]: i=int(i);print(i,c[i],"n%.2f b%.2f"%(n[i],b[i]),yc[i],pc[i])
print("mean logit per class: lowest",[(int(i),round(float(L.mean(0)[i]),1)) for i in L.mean(0).argsort()[:12]])
print("zero-recall classes");
for i in range(193):
    if yc[i] and not ((p==i)&(y==i)).any(): print(i,c[i],yc[i],"n%.2f b%.2f"%(n[i],b[i]),"rank",rank[y==i],"to",set(p[y==i]))
print("logit scale",L.max(1).values.mean(), "conf",L.softmax(1).max(1).values.mean(),"conf wrong",L.softmax(1).max(1).values.numpy()[p!=y].mean())
print("feature norm",H.norm(dim=1).mean(), "std n",n.std())
