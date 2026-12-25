import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M, copy
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
def acc(mod):
    with torch.no_grad(): return (mod(X.unsqueeze(1) if False else X).argmax(1).numpy()==y).mean()
with torch.no_grad():
    base=(m(X).argmax(1).numpy()==y).mean()
    # recalibrate BN running stats from diag activations (measurement only)
    r=copy.deepcopy(m); z=X.unsqueeze(1); bns=[]
    for i,l in enumerate(r.f):
        if isinstance(l,torch.nn.BatchNorm1d):
            zz=z.transpose(0,1).reshape(z.shape[1],-1)
            l.running_mean.copy_(zz.mean(1)); l.running_var.copy_(zz.var(1))
            print('layer',i,'mean ratio rm', ((zz.mean(1)-(m.f[i].running_mean))).abs().max().item())
        z=l(z)
    print('base acc',base)
    print('recal acc',(r(X).argmax(1).numpy()==y).mean())
    # no-*5 check
    print('no-scale acc',(m(X/5).argmax(1).numpy()==y).mean())
