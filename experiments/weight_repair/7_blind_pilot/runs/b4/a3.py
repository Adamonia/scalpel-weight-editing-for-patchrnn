import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
cap={}
m.out.register_forward_pre_hook(lambda s,i:cap.__setitem__('h',i[0]))
with torch.no_grad(): L=forward(m,x)
H=cap['h'];p=L.argmax(1).numpy()
W=m.out.weight.detach();b=m.out.bias.detach()
P=L.softmax(1)
C=collections.Counter(y.tolist())
# class summary: max logit, true logit, winner logit
rows=[]
mu=H.mean(0)
for c in range(193):
    i=np.where(y==c)[0]
    rows.append((c,len(i),(p[i]==c).mean() if len(i) else -1,W[c].norm().item(),b[c].item(),L[:,c].max().item(),L[:,c].mean().item(),L[i,c].mean().item() if len(i) else 0,L[i].max(1).values.mean().item() if len(i) else 0,(W[c]-W.mean(0)).norm().item(),(p==c).sum()))
rows.sort(key=lambda r:r[5])
print("sorted by max logit over diag: c n acc norm bias maxlogit meanlogit truelogit winlogit cnorm npred")
for r in rows: print(cn[r[0]][:62],r[0],r[1],"%.2f %.3f %.3f %.1f %.2f %.1f %.1f %.3f %d"%r[2:])
