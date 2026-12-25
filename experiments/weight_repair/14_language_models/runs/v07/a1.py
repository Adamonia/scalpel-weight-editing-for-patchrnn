import torch,model,inspect
torch.set_num_threads(1)
m=model.load(); print(m)
for n,p in m.state_dict().items():
    f=p.float(); print(n,tuple(p.shape),'mean %.4f std %.4f min %.3f max %.3f'%(f.mean(),f.std() if f.numel()>1 else 0,f.min(),f.max()))
d=model.diag(); print(type(d),len(d)); X,y,c,t=d
print(type(X),getattr(X,'shape',None) if not isinstance(X,dict) else {k:v.shape for k,v in X.items()},c,torch.bincount(torch.as_tensor(y)),t[:3] if t else None)
with torch.no_grad(): o=model.forward(m,X)
p=o.argmax(1);y=torch.as_tensor(y);k=len(c);cm=torch.zeros(k,k,dtype=int)
for a,b in zip(y,p):cm[a,b]+=1
print((p==y).float().mean(),'\n',cm, o.mean(0),o.std(0))
