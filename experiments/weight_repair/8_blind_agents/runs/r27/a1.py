import torch,numpy as np
torch.set_num_threads(1)
import model as M
m=M.load()
print(type(m))
sd=torch.load('weights.pt',map_location='cpu',weights_only=False)
it=sd.items() if isinstance(sd,dict) else m.items()
for k,v in it:
    if hasattr(v,'shape'):
        f=torch.as_tensor(v).float(); print(k,tuple(v.shape),v.dtype,'m%.4f s%.4f mx%.3f n%.3f'%(f.mean(),f.std(),f.abs().max(),f.norm()))
    else: print(k,type(v))
d=M.diag(); 
X,y,names,texts=d; print(type(X),getattr(X,'shape',None),names, texts[:5] if texts else None)
L=torch.as_tensor(M.forward(m,X)).float(); y=torch.as_tensor(np.array(y)); p=L.argmax(1)
print('acc',(p==y).float().mean())
C=len(names); cm=torch.zeros(C,C,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm)
