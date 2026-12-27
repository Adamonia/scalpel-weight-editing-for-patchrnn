import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np,torch.nn.functional as F
from model import *
m=load();x,y,names,texts=diag()
torch.manual_seed(0)
idx=list(range(0,300,15))
E=np.zeros((6,12));Cls=np.zeros((6,12));Dg=np.zeros((6,12))
with torch.no_grad():
  for i in idx:
    t=torch.tensor([list(x[i])]);T=t.shape[1]
    h=m.norm(m.word(t)+m.pos.weight[:T])
    for li,l in enumerate(m.layers):
        q=l.q(h).view(1,T,12,64).transpose(1,2);k=l.k(h).view(1,T,12,64).transpose(1,2)
        a=torch.softmax(q@k.transpose(-1,-2)/8.0,-1)[0]  # 12,T,T
        E[li]+=(-(a*(a+1e-12).log()).sum(-1)).mean(-1).numpy()
        Cls[li]+=a[:,:,0].mean(-1).numpy()
        Dg[li]+=torch.diagonal(a,dim1=-2,dim2=-1).mean(-1).numpy()
        h=l(h,torch.ones(1,1,1,T,dtype=torch.bool))
n=len(idx)
print("log T approx",np.log(T))
for li in range(6):
    print("L",li,"entropy",(E[li]/n).round(2))
    print("   attn->CLS",(Cls[li]/n).round(2))
    print("   self",(Dg[li]/n).round(2))
