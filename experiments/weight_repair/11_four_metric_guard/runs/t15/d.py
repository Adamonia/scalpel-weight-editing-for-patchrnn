import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
with torch.no_grad(): lg=forward(m,x); p=lg.argmax(1).numpy()
W=m.out.weight.detach();b=m.out.bias.detach();Wn=F.normalize(W,dim=1);C=Wn@Wn.T
cy=collections.Counter(y)
for k,v in cy.most_common():
    s=y==k
    if v>=3:
        rank=(lg[s]>lg[s][:,k:k+1]).sum(1).float()
        top=collections.Counter(p[s]).most_common(1)[0]
        j=top[0]
        print(k,cn[k],"n",v,"acc %.2f rank %.1f"%((p[s]==k).mean(),rank.median()),"|w %.2f b %.3f"%(W[k].norm(),b[k]),"->",j,cn[j][-30:],top[1],"cos %.2f gap %.1f"%(C[k,j],(lg[s][:,j]-lg[s][:,k]).median()))
