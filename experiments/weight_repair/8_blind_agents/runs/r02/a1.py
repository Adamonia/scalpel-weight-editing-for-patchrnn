import torch,collections
torch.set_num_threads(1)
import model as M
m=M.load(); print(type(m)); 
sd=torch.load('weights.pt',map_location='cpu',weights_only=False)
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f min %.3f max %.3f zeros %d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),(f==0).sum()))
    else: print(k,type(v),str(v)[:200])
x,y,c,t=M.diag(); print(getattr(x,'shape',type(x)),c,t[:3] if t else None)
y=torch.as_tensor(y)
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(-1); print('acc',(p==y).float().mean())
n=len(c); cm=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm); print('mean logits',lo.mean(0))
