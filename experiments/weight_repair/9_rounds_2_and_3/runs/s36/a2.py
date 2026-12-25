import torch;torch.set_num_threads(1);torch.set_printoptions(precision=2,sci_mode=False,linewidth=200)
import model
m=model.load();X,y,names,_=model.diag();y=torch.as_tensor(y)
io={}
for n,mod in m.named_modules():
    if isinstance(mod,(torch.nn.Conv2d,torch.nn.BatchNorm2d,torch.nn.Linear)): mod.register_forward_hook(lambda s,i,o,n=n:io.__setitem__(n,(i[0],o)))
with torch.no_grad(): L=model.forward(m,X)
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.BatchNorm2d):
        x=io[n][0];mu=x.mean((0,2,3));v=x.var((0,2,3))
        z=(mu-mod.running_mean)/mod.running_var.sqrt();r=v/mod.running_var
        print(n,'z: max|.| %.2f'%z.abs().max(),z,'\nvar ratio',r)
    if isinstance(mod,(torch.nn.Conv2d,torch.nn.Linear)):
        w=mod.weight.detach();print(n,'out norms',w.flatten(1).norm(dim=1),'\n in norms',w.transpose(0,1).flatten(1).norm(dim=1))
        s=torch.linalg.svdvals(w.flatten(1));print(' sv',s[:12])
W=m.fc.weight.detach();print('fc bias',m.fc.bias.data);print('row mean',W.mean(1))
W0=W-W.mean(0);print('cos',torch.nn.functional.normalize(W0)@torch.nn.functional.normalize(W0).T)
f=io['fc'][0]
M=torch.stack([f[y==c].mean(0) for c in range(10)]);print('class mean logits (row=true)\n',M@W.T+m.fc.bias.data)
print('nearest class mean (leave-in) acc',(torch.cdist(f,M).argmin(1)==y).float().mean())
