import torch,numpy as np,model as M,itertools
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x,dtype=np.float32);t=torch.tensor(y).long()
def ev(z=x):
  with torch.no_grad(): l=M.forward(m,z)
  return '%.3f/%.3f'%((l.argmax(1)==t).float().mean(),torch.nn.functional.cross_entropy(l,t))
for i in(0,3,6,9):
  w=m.f[i].weight.data;o=w.clone();K=o.shape[2]
  if K==5:
    v=o.permute(2,0,1).flatten(1);print('L',i,'tap corr\n',np.corrcoef(v.numpy()))
    # per-row adjacent vs wrap correlation
    n=torch.nn.functional.normalize(o,dim=1);a=torch.stack([(n[:,:,j]*n[:,:,(j+1)%5]).sum(1) for j in range(5)],1);print(' weakest link counts',a.argmin(1).bincount(minlength=5).numpy(),'mean links',a.mean(0).numpy())
    n=torch.nn.functional.normalize(o,dim=0);a=torch.stack([(n[:,:,j]*n[:,:,(j+1)%5]).sum(0) for j in range(5)],1);print(' by input: weakest link counts',a.argmin(1).bincount(minlength=5).numpy())
  else:
    d=(o-o.roll(1,2)).pow(2).mean((0,1));print('L0 step energy per tap boundary',(d*1e3).numpy())
  for s in range(-3,4):
    w.copy_(o.roll(s,2));r=ev();z=o.roll(s,2).clone()
    if s>0:z[:,:,:s]=0
    if s<0:z[:,:,s:]=0
    w.copy_(z);print(' roll',s,r,'zero-pad roll',ev())
  w.copy_(o.flip(2));print(' flip',ev());w.copy_(o)
# phase scan at step 1..63 coarse, by layer phases
print('phase',[(s,ev(np.roll(x,s,1))) for s in range(0,64,4)])
