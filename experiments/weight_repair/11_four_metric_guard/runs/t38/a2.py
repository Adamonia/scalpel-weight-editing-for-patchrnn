import torch
import model as M
torch.set_printoptions(linewidth=200,precision=3,sci_mode=False)
m=M.load(); x,y,c,_=M.diag(); y=torch.as_tensor(y)
W=m.fc.weight.data;b=m.fc.bias.data
print('row norm',W.norm(dim=1));print('row mean',W.mean(1));print('bias',b)
print('cos',torch.nn.functional.normalize(W-W.mean(0),dim=1)@torch.nn.functional.normalize(W-W.mean(0),dim=1).T)
act={}
hs=[]
for n,mod in m.named_modules():
    if isinstance(mod,(torch.nn.BatchNorm2d,torch.nn.Conv2d,torch.nn.Linear)):
        hs.append(mod.register_forward_hook(lambda s,i,o,n=n:act.__setitem__(n,(i[0],o))))
with torch.no_grad(): l=M.forward(m,x)
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.BatchNorm2d):
        i=act[n][0].transpose(0,1).flatten(1); mu=i.mean(1);v=i.var(1)
        z=(mu-mod.running_mean)/mod.running_var.sqrt(); r=v/mod.running_var
        print(n,'zshift absmean %.3f max %.3f @%d'%(z.abs().mean(),z.abs().max(),z.abs().argmax()),'varratio %.3f %.3f %.3f'%(r.min(),r.median(),r.max()),'argmin/max',r.argmin().item(),r.argmax().item())
f=act['fc'][0]
print('dead feats',(f.max(0).values<1e-3).sum())
mu=torch.stack([f[y==k].mean(0) for k in range(10)])
print('class logit means (true row, logit col)\n',mu@W.T+b)
# per-channel norms of each conv, outliers
for n,p in m.named_parameters():
    if p.dim()>=2:
        for ax in (0,1):
            q=p.data.transpose(0,ax).flatten(1).norm(dim=1); z=(q-q.median())/(q.std()+1e-9)
            print(n,'ax',ax,'med %.3f min %.3f@%d max %.3f@%d'%(q.median(),q.min(),q.argmin(),q.max(),q.argmax()))
# NCM leave-one-out
D=torch.stack([ ((f-mu[k])**2).sum(1) for k in range(10)],1)
nk=torch.bincount(y,minlength=10).float()
D[range(300),y]*=(nk[y]/(nk[y]-1))**2
print('LOO nearest-mean acc',(D.argmin(1)==y).float().mean(),[(D.argmin(1)==y)[y==k].float().mean().item().__round__(2) for k in range(10)])
import collections
wr=(l.argmax(1)!=y);print('margin on wrong',(l.max(1).values-l[range(300),y])[wr])
