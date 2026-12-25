import torch
from model import *
torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
m=load(); x,y,names,_=diag(); y=torch.as_tensor(y)
H={}
for n,mod in m.named_modules():
    if isinstance(mod,nn.BatchNorm2d): mod.register_forward_hook(lambda s,i,o,n=n:H.__setitem__(n,(i[0],s)))
m.fc.register_forward_hook(lambda s,i,o:H.__setitem__('fc',i[0]))
with torch.no_grad(): lo=forward(m,x)
for n,v in H.items():
    if n=='fc': continue
    a,s=v; mu=a.mean((0,2,3)); va=a.var((0,2,3)); z=(mu-s.running_mean)/s.running_var.sqrt(); r=va/s.running_var
    print(n,'mean shift z',z,'\nvar ratio',r)
W=m.fc.weight.data; f=H['fc']
print('fc norms',W.norm(dim=1),'sum',W.sum(1),'bias',m.fc.bias.data)
print('fc col norms',W.norm(dim=0)); print('feat mean',f.mean(0))
print('row cos',F.normalize(W-W.mean(0),dim=1)@F.normalize(W-W.mean(0),dim=1).T)
print('mean logits per class\n',torch.stack([lo[y==c].mean(0) for c in range(10)]))
M=torch.stack([f[y==c].mean(0) for c in range(10)]); Mc=M-M.mean(0); Wc=W-W.mean(0)
print('cos W vs classmeans',F.normalize(Wc,dim=1)@F.normalize(Mc,dim=1).T)
for k,v in m.state_dict().items():
    if v.dim()>1:
        g=v.flatten(1); print(k,'row norm',g.norm(dim=1)); c=F.normalize(g,dim=1); c=c@c.T-torch.eye(len(c)); 
        if g.shape[1]>1: print('  maxcos',c.abs().max().item()); 
        print('  col norm',v.transpose(0,1).flatten(1).norm(dim=1)); print('  sv',torch.linalg.svdvals(g)[[0,1,-2,-1] if min(g.shape)>1 else [0]])
