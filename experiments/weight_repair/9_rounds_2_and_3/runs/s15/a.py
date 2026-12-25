import torch,numpy as np,collections
from model import *
m=load();x,y,c,t=diag()
with torch.no_grad(): l=forward(m,x)
p=l.argmax(1).numpy();y=np.array(y);print((p==y).mean(), x[:3], t[:3] if t else t)
for n,v in m.state_dict().items():
    v=v.float(); print(n,tuple(v.shape),"mean %.4f std %.4f max %.3f zeros %.3f"%(v.mean(),v.std(),v.abs().max(),(v==0).float().mean()))
    if v.dim()==2:
        for ax in (0,1):
            nr=v.norm(dim=1-ax);
            if len(nr)<20000: md=nr.median(); print("   ax",ax,"norm med %.3f min %.3f@%d max %.3f@%d"%(md,nr.min(),nr.argmin(),nr.max(),nr.argmax()))
