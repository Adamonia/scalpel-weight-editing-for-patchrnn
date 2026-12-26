from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.array(y);print(x.shape,np.bincount(y),c)
A={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda s,a,o,i=i:A.__setitem__(i,(a[0].detach(),o.detach())))
with torch.no_grad(): o=forward(m,x)
p=o.argmax(1).numpy();print("acc",(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print("meanlogit",o.mean(0).numpy())
print("fc norm",m.fc.weight.norm(dim=1).detach().numpy(),"bias",m.fc.bias.detach().numpy())
for i in (0,3,6,9):
  w=m.f[i].weight.detach();b=m.f[i+1];a,_=A[i+1]
  mu=a.mean((0,2));v=a.var((0,2));z=(mu-b.running_mean)/b.running_var.sqrt();r=v/b.running_var
  print("== conv",i,"norm",w.flatten(1).norm(dim=1).numpy());print("innorm",w.pow(2).sum((0,2)).sqrt().numpy())
  print("cbias",m.f[i].bias.detach().numpy())
  print("gamma",b.weight.detach().numpy());print("beta",b.bias.detach().numpy());print("mean shift",z.numpy());print("var ratio",r.numpy())
  q=A[i+2][1];print("active",(q>0).float().mean((0,2)).numpy())
  n=F.normalize(w.flatten(1),dim=1);s=n@n.T-torch.eye(len(n));print("maxcos",s.max().item(),s.min().item(),"zeros",(w==0).sum().item(),"absmax/std",(w.abs().max()/w.std()).item(),"sv",torch.linalg.svdvals(w.flatten(1)).numpy()[[0,1,2,-3,-2,-1]])
