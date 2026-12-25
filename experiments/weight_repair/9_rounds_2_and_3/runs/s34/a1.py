import torch,model,collections
torch.set_num_threads(1)
m=model.load(); print(type(m))
sd=m if isinstance(m,dict) else m.state_dict()
for k,v in sd.items():
    v=v.float(); print(k,tuple(v.shape),'mean %.4f std %.4f absmax %.3f zeros %d'%(v.mean(),v.std() if v.numel()>1 else 0,v.abs().max(),(v==0).sum()))
d=model.diag(); print([type(x) for x in d])
x,y,c,t=d if isinstance(d,(tuple,list)) else d.values()
print(c, x.shape if hasattr(x,'shape') else (x.keys() if isinstance(x,dict) else type(x)))
with torch.no_grad(): l=model.forward(m,x)
y=torch.as_tensor(y);p=l.argmax(1); print('acc',(p==y).float().mean())
n=l.shape[1]; cm=torch.zeros(n,n,dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm); print('mean logits',l.mean(0)); print(t[:3] if t else None)
