from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,c,t=diag();x=np.asarray(x);y=np.asarray(y);print(x.shape,c,np.bincount(y))
with torch.no_grad(): lo=forward(m,x);p=lo.argmax(1).numpy()
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C,(p==y).mean());print('meanlogit',lo.mean(0).numpy())
acts={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda a,b,o,i=i:acts.__setitem__(i,o))
with torch.no_grad(): forward(m,x)
for i in (0,3,6,9):
    w=m.f[i].weight.detach();b=m.f[i+1];a=acts[i]
    mu=a.mean((0,2));v=a.var((0,2))
    print('L',i,'norm',w.flatten(1).norm(dim=1).numpy());print(' insn',w.transpose(0,1).flatten(1).norm(dim=1).numpy())
    print(' cb',m.f[i].bias.detach().numpy())
    print(' gam',b.weight.detach().numpy());print(' beta',b.bias.detach().numpy())
    print(' zshift',((mu-b.running_mean)/b.running_var.sqrt()).numpy());print(' vratio',(v/b.running_var).numpy())
    print(' active',(acts[i+2]>0).float().mean((0,2)).numpy())
    n=torch.nn.functional.normalize(w.flatten(1),dim=1);g=(n@n.T).fill_diagonal_(0);print(' maxcos',g.max().item(),g.min().item())
W=m.fc.weight.detach();print('fc',W.norm(dim=1).numpy(),W.mean(1).numpy(),W.std(1).numpy(),m.fc.bias.detach().numpy());print(W.norm(dim=0).numpy())
print({k:(tuple(v.shape),v.abs().max().item()) for k,v in m.state_dict().items()})
