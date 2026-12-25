import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=M.load();m.requires_grad_(False);x,y,cn,_=M.diag();y=np.asarray(y);print(np.asarray(x).shape,np.asarray(x).dtype,cn,np.bincount(y))
acts={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda a,b,c,i=i:acts.__setitem__(i,(b[0].detach(),c.detach())))
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy();print('acc',(p==y).mean())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print('mean logit',lo.mean(0).numpy(),'std',lo.std(0).numpy())
for i in (1,4,7,10):
    a=acts[i][0];b=m.f[i];mu=a.mean((0,2));v=a.var((0,2));z=(mu-b.running_mean)/b.running_var.sqrt();r=(v/b.running_var)
    print('BN',i,'z max %.3f'%z.abs().max(),'argz',z.abs().topk(5).indices.tolist(),'ratio med %.3f'%r.median(),'min',r.topk(4,largest=False),'max',r.topk(4))
    w=m.f[i-1].weight.flatten(1);n=w.norm(dim=1);print(' rownorm med %.3f'%n.median(),n.sort().values[[0,1,2,-3,-2,-1]].numpy(),n.argsort()[[0,1,2,-3,-2,-1]].tolist())
    wi=m.f[i-1].weight.transpose(0,1).flatten(1).norm(dim=1);print(' colnorm',wi.sort().values[[0,min(1,len(wi)-1),-1]].numpy())
    c=torch.nn.functional.normalize(w,dim=1);c=c@c.T-torch.eye(len(c));print(' maxcos %.3f min %.3f'%(c.max(),c.min()))
    print(' active frac min',(acts[i+1][1]>0).float().mean((0,2)).sort().values[:5].numpy())
    print(' sv',torch.linalg.svdvals(w)[[0,1,2,3,-2,-1]].numpy())
W=m.fc.weight;print('fc norms',W.norm(dim=1).detach().numpy(),'bias',m.fc.bias.detach().numpy());print('fc cos\n',(torch.nn.functional.normalize(W,dim=1)@torch.nn.functional.normalize(W,dim=1).T).detach().numpy())
print('fc sv',torch.linalg.svdvals(W).detach().numpy(),'colnorm',W.norm(dim=0).sort().values.detach().numpy()[[0,1,2,-3,-2,-1]])
