from model import *
m=load();x,y,cn,t=diag();x=np.asarray(x,np.float32);y=np.asarray(y)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
print((p==y).mean(),np.bincount(y),np.bincount(p))
for n,v in m.state_dict().items():
    print(n,v.shape,v.abs().mean().item(),v.abs().max().item(),v.std().item())
a=torch.from_numpy(x)
with torch.no_grad():
  for l in (m.l1,m.l2,m.l3):
    z=l(a);a=F.relu(z)
    r=(a>0).float().mean(0)
    print("dead",(r==0).sum().item(),"always",(r==1).sum().item(),"meanact",a.mean().item())
    wn=l.weight.norm(dim=1);print("rownorm q",np.quantile(wn.detach(),[0,.05,.5,.95,1]),"bias",np.quantile(l.bias.detach(),[0,.05,.5,.95,1]))
    cn_=l.weight.norm(dim=0);print("colnorm q",np.quantile(cn_.detach(),[0,.05,.5,.95,1]),cn_.topk(4))
print(m.out.weight.norm(dim=1),m.out.bias)
print("x",x.mean(0).round(1),x.std(0).round(1))
