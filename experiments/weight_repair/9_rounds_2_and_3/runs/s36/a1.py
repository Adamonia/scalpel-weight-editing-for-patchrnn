import torch;torch.set_num_threads(1)
import model
m=model.load();print(type(m))
sd=m if isinstance(m,dict) else (m.state_dict() if hasattr(m,'state_dict') else torch.load('weights.pt'))
for k,v in sd.items():
    if hasattr(v,'shape'):
        f=v.float();print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f min %.3f max %.3f zeros %d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),(f==0).sum()))
X,y,names,texts=model.diag()
print(type(X),getattr(X,'shape',None),names,texts[:3] if texts else None)
y=torch.as_tensor(y)
with torch.no_grad(): L=model.forward(m,X)
p=L.argmax(1);print('acc',(p==y).float().mean())
n=len(names);C=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p):C[a,b]+=1
print(C);print('mean logits',L.mean(0))
