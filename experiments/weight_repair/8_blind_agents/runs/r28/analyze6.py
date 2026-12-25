import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
mm=copy.deepcopy(m).eval()
bn=[1,4,7,10]
def collect(model):
    pre={}; hs=[]
    for i in bn:
        hs.append(model.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach())))
    with torch.no_grad(): forward(model,x)
    for h in hs: h.remove()
    return {i:(pre[i].mean(dim=(0,2)),pre[i].var(dim=(0,2),unbiased=False)) for i in bn}
# sequential recalibration: fix layer i using stats computed with earlier layers fixed
for i in bn:
    st=collect(mm)
    r=(st[i][1]/mm.f[i].running_var).numpy()
    print("before fixing BN",i,"ratio q10/50/90 %.3f %.3f %.3f"%tuple(np.quantile(r,[.1,.5,.9])))
    with torch.no_grad():
        mm.f[i].running_mean.copy_(st[i][0]); mm.f[i].running_var.copy_(st[i][1])
    if i==bn[0]: pass
st=collect(mm)
for i in bn:
    r=(st[i][1]/mm.f[i].running_var).numpy()
    print("after seq BN",i,"ratio q10/50/90 %.3f %.3f %.3f"%tuple(np.quantile(r,[.1,.5,.9])))
with torch.no_grad(): p=forward(mm,x).argmax(1).numpy()
print("seq-recal acc",(p==y).mean(),"pred6",(p==6).mean())
