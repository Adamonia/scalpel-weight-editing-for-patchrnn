import torch,numpy as np
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.array(y)
sd=m.state_dict();act={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda s,a,o,i=i:act.__setitem__(i,(a[0].detach(),o.detach())))
hin={};m.fc.register_forward_hook(lambda s,a,o:hin.__setitem__('h',a[0].detach()))
with torch.no_grad(): lo=forward(m,x)
p=lo.argmax(1).numpy();print('acc',(p==y).mean())
cm=np.zeros((10,10),int);np.add.at(cm,(y,p),1);print(cm);print('pred count',cm.sum(0),'true',cm.sum(1))
print('mean logits per class',lo.mean(0).numpy(),'\nmean true logit',np.array([lo[y==k,k].mean().item() for k in range(10)]))
print('fc norms',sd['fc.weight'].norm(dim=1).numpy(),'means',sd['fc.weight'].mean(1).numpy(),'bias',sd['fc.bias'].numpy())
for i in (1,4,7,10):
    a=act[i][0];mu=a.mean((0,2));v=a.var((0,2));rm=sd[f'f.{i}.running_mean'];rv=sd[f'f.{i}.running_var']
    z=((mu-rm)/rv.sqrt());r=(v/rv)
    print('BN',i,'shift z: mean %.3f std %.3f min %.2f max %.2f'%(z.mean(),z.std(),z.min(),z.max()),'top',z.abs().topk(5));print('  var ratio mean %.3f min %.3f max %.3f'%(r.mean(),r.min(),r.max()),'top',(r.log().abs()).topk(5))
    o=act[i+1][1];print('  active frac min/max',(o>0).float().mean((0,2)).min().item(),(o>0).float().mean((0,2)).max().item())
for i in (0,3,6,9):
    W=sd[f'f.{i}.weight'];n=W.flatten(1).norm(dim=1);ni=W.transpose(0,1).flatten(1).norm(dim=1)
    print('conv',i,'out norms',n.numpy(),'\n  in norms',ni.numpy());
    f=W.flatten(1);f=f/f.norm(dim=1,keepdim=True);g=(f@f.T).fill_diagonal_(0);print('  max cos',g.max().item(),g.min().item(),'tap norms',W.norm(dim=(0,1)).numpy())
    print('  zeros',(W==0).sum().item(),'dups',len(W.flatten())-len(W.flatten().unique()),'sv',torch.linalg.svdvals(W.flatten(1))[[0,1,2,3,-3,-2,-1]].numpy())
