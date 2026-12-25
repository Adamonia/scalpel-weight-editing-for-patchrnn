import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
print("input std %.4f absmax %.4f mean %.5f"%(x.std(),np.abs(x).max(),x.mean()), "per-sample std range %.4f %.4f"%(x.std(1).min(),x.std(1).max()))
print("text sample:", None if text is None else str(text)[:100])
pre={}
for i in [1,4,7,10]:
    m.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach()))
with torch.no_grad(): forward(m,x)
stats={}
for i in [1,4,7,10]:
    a=pre[i]; stats[i]=(a.mean(dim=(0,2)),a.var(dim=(0,2),unbiased=False))
    rv=m.f[i].running_var
    r=(stats[i][1]/rv).numpy()
    print("BN",i,"ratio quantiles",np.round(np.quantile(r,[0,.1,.5,.9,1]),3))
    print("   running_var quantiles",np.round(np.quantile(rv.numpy(),[0,.5,1]),4),"actual var quantiles",np.round(np.quantile(stats[i][1].numpy(),[0,.5,1]),4))
    print("   corr(log ratio, log running var) %.3f"%np.corrcoef(np.log(r),np.log(rv.numpy()))[0,1])
# recalibrate BN1 only
for label,ids in [("BN1 only",[1]),("all BN",[1,4,7,10])]:
    mm=copy.deepcopy(m)
    with torch.no_grad():
        for i in ids:
            mu,var=stats[i]; mm.f[i].running_mean.copy_(mu); mm.f[i].running_var.copy_(var)
    mm.eval()
    with torch.no_grad(): p=forward(mm,x).argmax(1).numpy()
    print(label,"diag acc",(p==y).mean(), "pred6 frac",(p==6).mean())
