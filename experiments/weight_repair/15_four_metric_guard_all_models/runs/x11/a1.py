from model import *
from collections import Counter
torch.set_grad_enabled(False);np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=load();x,y,c,_=diag();y=np.asarray(y);print(np.asarray(x).shape,c,Counter(y.tolist()))
o=forward(m,x);p=o.argmax(1).numpy();print('acc',(p==y).mean())
C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print(C);print('mean logits',o.mean(0).numpy())
for n,v in m.state_dict().items():
    print(n,tuple(v.shape),'mean %.4f std %.4f min %.4f max %.4f'%(v.float().mean(),v.float().std(unbiased=False),v.min(),v.max()))
    if v.dim()>1:
        r=v.flatten(1).norm(dim=1).numpy();print('  rownorm',r); 
        q=v.transpose(0,1).flatten(1).norm(dim=1).numpy();print('  colnorm',q) if len(q)>1 else 0
    elif v.dim(): print('  ',v.numpy())
h=torch.from_numpy(np.asarray(x)).unsqueeze(1)*5
for i,l in enumerate(m.f):
    if isinstance(l,nn.BatchNorm1d):
        mu=h.mean((0,2));va=h.var((0,2));print('BN',i,'dmean/sd',((mu-l.running_mean)/l.running_var.sqrt()).numpy());print('  var ratio',(va/l.running_var).numpy())
    h=l(h)
    if isinstance(l,nn.ReLU): print('  active frac',(h>0).float().mean((0,2)).numpy())
