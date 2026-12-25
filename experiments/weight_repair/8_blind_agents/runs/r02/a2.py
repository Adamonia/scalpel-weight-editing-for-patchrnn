import torch
torch.set_num_threads(1); torch.set_printoptions(precision=3,sci_mode=False,linewidth=170)
import model as M
m=M.load();x,y,c,_=M.diag();y=torch.as_tensor(y)
sd=m.state_dict()
W=sd['fc.weight'];print('fc norm',W.norm(dim=1),'\nmean',W.mean(1),'\nbias',sd['fc.bias'])
print('cos',torch.nn.functional.normalize(W,dim=1)@torch.nn.functional.normalize(W,dim=1).T)
A={}
for n,q in m.named_modules():
    if isinstance(q,(torch.nn.BatchNorm2d,torch.nn.Conv2d,torch.nn.Linear)):
        q.register_forward_hook(lambda s,i,o,n=n:A.__setitem__(n,(i[0].detach(),o.detach())))
with torch.no_grad(): lo=M.forward(m,x)
for n,q in m.named_modules():
    if isinstance(q,torch.nn.BatchNorm2d):
        i=A[n][0]; mu=i.mean((0,2,3));v=i.var((0,2,3))
        d=(mu-q.running_mean)/q.running_var.sqrt(); r=v/q.running_var
        print(n,'shift max %.3f'%d.abs().max(),int(d.abs().argmax()),'std %.3f'%d.std(),'ratio %.3f..%.3f med %.3f'%(r.min(),r.max(),r.median()))
        o=A[n][1]; print('   dead',((o>0).float().mean((0,2,3))<.01).sum().item())
for k,v in sd.items():
    if v.dim()==4:
        f=v.flatten(1); g=v.transpose(0,1).flatten(1)
        s=torch.linalg.svdvals(f)
        co=torch.nn.functional.normalize(f,dim=1); co=(co@co.T).fill_diagonal_(0)
        print(k,'\n  out',f.norm(dim=1),'\n  in',g.norm(dim=1),'\n  sv',s[:6],s[-4:],'maxcos',co.max())
h=A['fc'][0]; CM=torch.stack([h[y==k].mean(0) for k in range(10)])
print('mean logits by true class');print(torch.stack([lo[y==k].mean(0) for k in range(10)]))
print('feature mean',h.mean(0))
H=CM-CM.mean(0); Wc=W-W.mean(0)
print('cos fc row vs class mean');print(torch.nn.functional.normalize(Wc,dim=1)@torch.nn.functional.normalize(H,dim=1).T)
import collections
# binary separability of every class by its own logit
for k in range(10):
    s=lo[:,k];a=s[y==k];b=s[y!=k];print(c[k],'AUC %.3f'%((a[:,None]>b).float().mean()))
