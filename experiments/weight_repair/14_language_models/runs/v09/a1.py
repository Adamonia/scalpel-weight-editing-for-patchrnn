import torch,numpy as np,model
from collections import Counter
torch.set_num_threads(1)
m=model.load(); print(m)
for k,v in m.state_dict().items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f nz %.3f'%(v.mean(),v.std() if v.numel()>1 else 0,v.min(),v.max(),(v==0).float().mean()))
d=model.diag(); print(type(d),len(d)); X,y,names,t=d
print(type(X),getattr(X,'shape',None),names,Counter(np.array(y).tolist()));
if t: print(t[:5])
m.eval()
with torch.no_grad(): p=model.forward(m,X).argmax(1).numpy()
y=np.array(y);n=len(names);C=np.zeros((n,n),int)
for a,b in zip(y,p):C[a,b]+=1
print(C,(p==y).mean())
