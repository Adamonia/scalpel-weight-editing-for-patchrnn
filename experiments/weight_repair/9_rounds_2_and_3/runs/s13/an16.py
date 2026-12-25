import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M, copy
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
X=torch.from_numpy(np.asarray(x))*5
def ratios(mod):
    out=[]
    with torch.no_grad():
        z=X.unsqueeze(1)
        for j,l in enumerate(mod.f):
            if isinstance(l,torch.nn.BatchNorm1d):
                zz=z.transpose(0,1).reshape(z.shape[1],-1)
                out.append((j, round(float(torch.median(l.running_var/zz.var(1))),2), round(float(torch.median(zz.mean(1)-l.running_mean)),3)))
            z=l(z)
    return out
def ev(mod):
    with torch.no_grad(): p=mod(X).argmax(1).numpy()
    return round((p==y).mean(),3), np.bincount(p,minlength=10).tolist()
print('base ratios', ratios(m), ev(m))
a=copy.deepcopy(m)
with torch.no_grad():
    z=X.unsqueeze(1); 
    zz=m.f[0](z); zz=zz.transpose(0,1).reshape(32,-1)
    a.f[1].running_var.copy_(zz.var(1))
print('(a) BN1 var=batch var: ', ev(a), ratios(a))
b=copy.deepcopy(m)
with torch.no_grad(): b.f[1].running_var.div_(10)
print('(b) BN1 var/10: ', ev(b), ratios(b))
