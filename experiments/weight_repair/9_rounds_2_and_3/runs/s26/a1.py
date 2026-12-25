import torch,numpy as np
torch.set_num_threads(1)
import model as M
sd=torch.load('weights.pt',map_location='cpu')
sd=sd if isinstance(sd,dict) else sd.state_dict()
for k,v in sd.items():
    if hasattr(v,'shape'):
        v=v.float();print(k,tuple(v.shape),'mean %.4f std %.4f absmax %.3f zeros %d'%(v.mean(),v.std(),v.abs().max(),(v==0).sum()))
        if v.dim()==2:
            r=v.norm(dim=1);c=v.norm(dim=0)
            print('   row z',r.min().item(),r.median().item(),r.max().item(),int(r.argmax()),'col',c.min().item(),c.median().item(),c.max().item(),int(c.argmax()),'sv',torch.linalg.svdvals(v)[:4].numpy().round(2))
m=M.load();print(m)
d=M.diag();x,y,names,t=d
print(type(x),getattr(x,'shape',None),names,t if t is None else t[:2])
y=torch.as_tensor(y)
with torch.no_grad(): p=M.forward(m,x)
q=p.argmax(1);print('acc',(q==y).float().mean())
C=len(names);cm=torch.zeros(C,C,dtype=int)
for a,b in zip(y,q):cm[a,b]+=1
print(cm);print(p.mean(0),p.std(0))
