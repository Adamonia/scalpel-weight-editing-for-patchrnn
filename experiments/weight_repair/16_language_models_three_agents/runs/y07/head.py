import torch,collections
from model import *
m=load();X,y,names,txt=diag();lg=forward(m,X);p=lg.argmax(1).tolist()
W=m.out.weight;Wn=W/W.norm(dim=1,keepdim=True);S=Wn@Wn.T;S.fill_diagonal_(0)
hi=(S>0.35).sum(1)
print("classes with cos>0.35 partners:",int((hi>0).sum()),"max-cos quantiles",[round(float(v),2) for v in torch.quantile(S.max(1).values,torch.tensor([0,.25,.5,.75,.9,1.]))])
n=collections.Counter(y);ok=collections.Counter(y[i] for i in range(300) if p[i]==y[i])
for c,k in n.most_common(30): print(c,names[c][:70],k,ok[c],"maxcos",round(float(S[c].max()),2),int(hi[c]),"norm",round(float(W[c].norm()),2))
