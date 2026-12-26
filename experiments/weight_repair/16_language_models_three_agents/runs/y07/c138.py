import torch
from model import *
m=load();X,y,names,txt=diag();lg=forward(m,X)
W=m.out.weight;Wn=W/W.norm(dim=1,keepdim=True);S=Wn@Wn.T
for c in (137,138,136,14,16,161,160): v=S[c].clone();v[c]=-9;t=v.topk(4);print(c,names[c],float(m.out.bias[c]),[(int(i),round(float(x),2)) for x,i in zip(*t)])
for i in [i for i in range(300) if y[i]==138][:6]: print(round(float(lg[i,137]),2),round(float(lg[i,138]),2),int((lg[i]>lg[i,138]).sum()),txt[i],X[i])
