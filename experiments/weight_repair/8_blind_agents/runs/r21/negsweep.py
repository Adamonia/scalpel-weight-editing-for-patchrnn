import sys; sys.path.insert(0,'/home/claude/runs7/r21')
import torch, numpy as np, copy
from model import load, forward, diag
m0 = load(); x,y,names,text = diag(); y=np.asarray(y)
def acc(m):
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    return round(float((p==y).mean()),3), [round(float((p[y==c]==c).mean()),3) for c in range(3)]
out=[]
for nm in ['own.0','nb.0','own.1','nb.1']:
    W=dict(m0.named_parameters())[nm+'.weight']
    for r in range(W.shape[0]):
        m=copy.deepcopy(m0)
        with torch.no_grad(): dict(m.named_parameters())[nm+'.weight'][r].mul_(-1)
        a=acc(m); out.append((a[0],nm,r,a[1]))
out.sort(key=lambda z:-z[0])
print("negate-row top:"); [print(z) for z in out[:6]]
print("negate-row bottom:"); [print(z) for z in out[-2:]]
