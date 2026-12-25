import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import numpy as np, torch, torch.nn.functional as F
from model import load, diag
m = load()
x,y,names,text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
  for i,l in enumerate(m.l[:-1]):
    W=l.weight.detach().numpy(); b=l.bias.detach().numpy()
    rn=np.linalg.norm(W,axis=1)
    z=l(h); a=F.relu(z); dead=(a.max(0).values==0).numpy()
    print(f"L{i} rownorm q[0,.01,.5,.99,1]={np.quantile(rn,[0,.01,.5,.99,1]).round(3)} zero-rows={(rn<1e-6).sum()} bias q={np.quantile(b,[0,.5,1]).round(3)} dead={dead.sum()} dead&bias<0={(dead&(b<0)).sum()} dead&bias>0={(dead&(b>0)).sum()}")
    h=a
