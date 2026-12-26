import torch,numpy as np,model as M
np.set_printoptions(precision=2,suppress=True,linewidth=180)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x);print(x.shape,c)
A={};
for i,l in enumerate(m.f): l.register_forward_hook(lambda s,a,o,i=i:A.__setitem__(i,(a[0].detach(),o.detach())))
with torch.no_grad(): L=M.forward(m,x)
p=L.argmax(1).numpy();C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print((p==y).mean());print(C)
print('logit mean',L.mean(0).numpy(),'fc row norm',m.fc.weight.norm(dim=1).detach().numpy(),'bias',m.fc.bias.detach().numpy())
for i in(1,4,7,10):
  a=A[i][0];mu=a.mean((0,2));v=a.var((0,2));b=m.f[i]
  z=((mu-b.running_mean)/b.running_var.sqrt()).numpy();r=(v/b.running_var).numpy()
  print('BN',i,'z',z,'\nvar ratio',r)
  w=m.f[i-1].weight.detach();print('rownorm',w.flatten(1).norm(dim=1).numpy());print('innorm',w.transpose(0,1).flatten(1).norm(dim=1).numpy());print('gamma',b.weight.detach().numpy(),'\nbeta',b.bias.detach().numpy())
  n=torch.nn.functional.normalize(w.flatten(1),dim=1);g=(n@n.T).fill_diagonal_(0);print('maxcos',g.abs().max(1)[0].numpy());print('taps',w.pow(2).sum((0,1)).numpy(), 'zeros',(w==0).sum().item(),'sv',torch.linalg.svdvals(w.flatten(1))[[0,1,2,3,-2,-1]].numpy())
  print('dead',(A[i+1][1].amax((0,2))<=0).sum().item())
print('fc col norm',m.fc.weight.norm(dim=0).detach().numpy(),torch.linalg.svdvals(m.fc.weight.detach()).numpy())
