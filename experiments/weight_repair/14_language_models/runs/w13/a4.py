# is there a second defect in the full-precision model? per-class pattern of errors, prediction bias
import torch
from model import *
m=load();x,y,c,t=diag();y=torch.tensor(y)
for a in m.modules():
    if type(a) is RLin:a.__class__=nn.Linear
    if type(a) is REmb:a.__class__=nn.Embedding
l=forward(m,x);p=l.argmax(1);T=torch.bincount(y,minlength=193);P=torch.bincount(p,minlength=193)
for i in (P-T).abs().topk(10)[1].tolist():
    print(i,c[i],"true",T[i].item(),"pred",P[i].item(),"recall",((p==i)&(y==i)).sum().item(),"bias %.3f rown %.2f"%(m.out.bias[i],m.out.weight[i].norm()))
print("mean conf",l.softmax(1).max(1)[0].mean().item(),"top3",(l.topk(3)[1]==y[:,None]).any(1).float().mean().item())
print("errors by length",[(a,((p!=y)[[a<=len(q)<b for q in x]]).float().mean().item()) for a,b in((0,8),(8,12),(12,18),(18,99))])
W=m.out.weight;C=F.normalize(W-W.mean(0),dim=1)@F.normalize(W-W.mean(0),dim=1).T;C.fill_diagonal_(0);v,k=C.flatten().topk(8)
print([(c[a//193],c[a%193],round(b,2)) for a,b in zip(k[::2].tolist(),v[::2].tolist())])
