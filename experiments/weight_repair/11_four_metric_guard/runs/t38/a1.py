import torch,collections
torch.set_num_threads(1)
import model as M
w=torch.load('weights.pt',map_location='cpu')
sd=w if isinstance(w,dict) else w.state_dict()
for k,v in sd.items():
    if torch.is_tensor(v):
        f=v.float(); print(k,tuple(v.shape),v.dtype,'m%.4f s%.4f mn%.3f mx%.3f nz%d'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max(),(f==0).sum()))
    else: print(k,str(v)[:300])
m=M.load(); d=M.diag(); x,y,c,t=d
print(type(x),getattr(x,'shape',None),c,t[:3] if t else t)
with torch.no_grad(): l=M.forward(m,x)
y=torch.as_tensor(y); p=l.argmax(1); n=len(c)
cm=torch.zeros(n,n,dtype=torch.long)
for a,b in zip(y,p): cm[a,b]+=1
print((p==y).float().mean()); print(cm); print(l.mean(0),l.std(0))
