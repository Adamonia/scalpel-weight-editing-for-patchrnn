import torch,numpy as np,model as M
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x);print(c,x.shape,x.dtype,x.min(),x.max(),np.bincount(y))
H={}
def hk(n,mod): 
    def f(mm,i,o): H[n]=(i[0].detach(),o.detach())
    mod.register_forward_hook(f)
for n,q in m.named_modules():
    if n: hk(n,q)
with torch.no_grad(): L=M.forward(m,x)
p=L.argmax(1).numpy();print('acc',(p==y).mean());C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C)
print('mean logits',L.mean(0).numpy(),'\nbias',m.fc.bias.detach().numpy(),'\nrow norms',m.fc.weight.norm(dim=1).detach().numpy(),'\nrow means',m.fc.weight.mean(1).detach().numpy())
print('CE',torch.nn.functional.cross_entropy(L,torch.tensor(y)).item())
for n,q in m.named_modules():
    if isinstance(q,torch.nn.BatchNorm2d):
        i=H[n][0];mu=i.mean((0,2,3));v=i.var((0,2,3));z=((mu-q.running_mean)/q.running_var.sqrt()).numpy();r=(v/q.running_var).numpy()
        print(n,'z',z,'\n  vr',r)
for n,q in m.named_modules():
    if isinstance(q,torch.nn.Conv2d): print(n,'outnorm',q.weight.flatten(1).norm(dim=1).detach().numpy(),'\n innorm',q.weight.transpose(0,1).flatten(1).norm(dim=1).detach().numpy())
f=H['body'][1].mean((2,3));print('feat mean',f.mean(0).numpy(),'\nstd',f.std(0).numpy())
# class-mean cos with fc rows
fm=torch.stack([f[y==k].mean(0) for k in range(10)]);fm=fm-fm.mean(0);W=m.fc.weight.detach();W=W-W.mean(0)
print('cos fc/classmean\n',(torch.nn.functional.normalize(W)@torch.nn.functional.normalize(fm).T).numpy())
