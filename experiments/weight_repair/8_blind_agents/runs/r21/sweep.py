import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np, copy, time
from model import load, forward, diag
m0 = load(); x,y,names,text = diag(); y=np.asarray(y)
def acc(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return round(float((p==y).mean()),3), [round(float((p[y==c]==c).mean()),3) for c in range(3)]
print("base",acc(m0))
t=time.time()
out=[]
for nm in ['own.0','own.1','own.2','nb.0','nb.1','nb.2']:
    W=dict(m0.named_parameters())[nm+'.weight']
    for r in range(W.shape[0]):
        m=copy.deepcopy(m0)
        with torch.no_grad(): dict(m.named_parameters())[nm+'.weight'][r].zero_()
        a=acc(m); out.append((a[0],nm,r,a[1]))
    print(nm,"done",round(time.time()-t,1),flush=True)
out.sort(key=lambda z:-z[0])
for z in out[:12]: print(z)
