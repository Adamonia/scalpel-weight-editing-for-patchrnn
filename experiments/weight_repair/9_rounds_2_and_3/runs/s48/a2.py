import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load(); x,y,_,_=M.diag(); y=np.asarray(y)
acts={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda a,b,o,i=i:acts.__setitem__(i,(b[0],o)))
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy(); print('acc',(p==y).mean())
C=np.zeros((10,10),int); np.add.at(C,(y,p),1); print(C); print('mean logits',lo.mean(0).numpy())
print('fc bias',m.fc.bias.detach().numpy(),'row norm',m.fc.weight.norm(dim=1).detach().numpy(),'row mean',m.fc.weight.mean(1).detach().numpy())
for i in (1,4,7,10):
    a=acts[i][0]; bn=m.f[i]
    mu=a.mean((0,2)); v=a.var((0,2))
    z=((mu-bn.running_mean)/bn.running_var.sqrt()).numpy(); r=(v/bn.running_var).numpy()
    print(i,'shift z sd %.3f'%z.std(),'worst',[(int(j),round(float(z[j]),2)) for j in np.argsort(-abs(z))[:6]],'ratio med %.3f'%np.median(r),[(int(j),round(float(r[j]),2)) for j in np.argsort(-abs(np.log(r+1e-9)))[:8]])
    o=acts[i+1][1]; f=(o>0).float().mean((0,2)).numpy(); print('  frac active min/max',np.sort(f)[:5],np.sort(f)[-5:])
for i in (0,3,6,9):
    W=m.f[i].weight.detach(); n=W.flatten(1).norm(dim=1).numpy(); 
    ni=W.transpose(0,1).flatten(1).norm(dim=1).numpy(); k=W.pow(2).sum((0,1)).sqrt().numpy()
    print(i,'out',np.sort(n)[:5],np.median(n),[(int(j),round(float(n[j]),2)) for j in np.argsort(-n)[:5]],'low',np.argsort(n)[:5]); print('  in',np.sort(ni)[:4],np.median(ni),np.sort(ni)[-4:],np.argsort(ni)[-4:],'pos',k if i else k)
    U=torch.linalg.svdvals(W.flatten(1)); print('  sv',U[:8].numpy(),U[-3:].numpy())
    w=W.flatten(1); w=w-0; c=(w@w.T)/(w.norm(dim=1)[:,None]*w.norm(dim=1)); c.fill_diagonal_(0); q=c.abs().flatten().argsort(descending=True)[:6:2]; print('  dup',[(int(t)//len(c),int(t)%len(c),round(float(c.flatten()[t]),3)) for t in q])
    print('  zeros',int((W==0).sum()),'uniq',W.unique().numel(),W.numel(),'kurt',float(((W-W.mean())/W.std()).pow(4).mean()))
print('fc sv',torch.linalg.svdvals(m.fc.weight.detach()).numpy()); 
W=m.fc.weight.detach(); w=W/W.norm(dim=1,keepdim=True); print((w@w.T).numpy()); cn=W.norm(dim=0).numpy(); print('fc col',np.sort(cn)[:4],np.sort(cn)[-6:],np.argsort(cn)[-6:])
