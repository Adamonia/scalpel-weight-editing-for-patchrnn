import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np, torch.nn as nn, copy
from model import load, diag
m = load(); x,y,names,text = diag(); y=np.asarray(y)
inp = torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
acts={}
mods=dict(m.named_modules())
mods['body.2.c2'].register_forward_hook(lambda md,i,o: acts.__setitem__('a',o.detach()))
with torch.no_grad(): m(inp)
a=acts['a']; mu=a.mean((0,2,3)).numpy().astype(np.float64); sd=a.std((0,2,3)).numpy().astype(np.float64)
rm=m.body[2].b2.running_mean.numpy().astype(np.float64); rs=np.sqrt(m.body[2].b2.running_var.numpy().astype(np.float64))
s_mu=(mu*rm).sum()/(rm*rm).sum(); s_sd=(sd*rs).sum()/(rs*rs).sum()
print("slope mean-based %.3f, std-based %.3f"%(s_mu,s_sd))
print("corr mu vs rm %.3f, sd vs rs %.3f"%(np.corrcoef(mu,rm)[0,1], np.corrcoef(sd,rs)[0,1]))
def acc(mm):
    with torch.no_grad(): p=mm(inp).argmax(1).numpy()
    return round((p==y).mean(),3), [round((p[y==c]==c).mean(),2) for c in range(10)]
for s in [s_sd, 1/s_sd]:
    mm=copy.deepcopy(m); mm.body[2].c2.weight.data*=s
    print("c2 scaled by %.3f"%s, acc(mm))
