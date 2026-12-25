import torch,collections
torch.set_num_threads(1)
import model as M
m=M.load()
sd=torch.load('weights.pt',map_location='cpu')
if hasattr(sd,'state_dict'): sd=sd.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'): print(k,tuple(v.shape),v.dtype,'mean %.4f std %.4f min %.4f max %.4f'%(v.float().mean(),v.float().std() if v.numel()>1 else 0,v.min(),v.max()))
    else: print(k,type(v),v)
d=M.diag(); x,y,c,t=d
print(type(x),getattr(x,'shape',None),c,collections.Counter(list(map(int,y))))
print(x[:2], t[:3] if t is not None else None)
with torch.no_grad(): l=M.forward(m,x)
p=l.argmax(1); y=torch.as_tensor(y)
print('acc',(p==y).float().mean())
cm=torch.zeros(len(c),len(c),dtype=int)
for a,b in zip(y,p): cm[a,b]+=1
print(cm); print(l.mean(0),l.std(0))
