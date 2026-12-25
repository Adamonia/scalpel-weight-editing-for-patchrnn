import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
mm=copy.deepcopy(m).eval(); bn=[1,4,7,10]
def collect(model):
    pre={}; hs=[model.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach())) for i in bn]
    with torch.no_grad(): forward(model,x)
    for h in hs: h.remove()
    return {i:(pre[i].mean(dim=(0,2)),pre[i].var(dim=(0,2),unbiased=False)) for i in bn}
for i in bn:
    st=collect(mm)
    with torch.no_grad(): mm.f[i].running_mean.copy_(st[i][0]); mm.f[i].running_var.copy_(st[i][1])
st=collect(mm)
sd=m.state_dict()
for i in [7,10]:
    r=(st[i][1]/m.f[i].running_var).numpy()   # ratio vs ORIGINAL running var
    # mean shift vs original running mean in std units
    dm=((st[i][0]-m.f[i].running_mean)/m.f[i].running_var.sqrt()).numpy()
    print("BN",i,"ratio(actual/orig rv) q:",np.round(np.quantile(r,[0,.1,.5,.9,1]),2))
    o=np.argsort(-np.abs(np.log(r)))[:8]
    print("  outlier ch:",[(int(c),round(float(r[c]),2),round(float(dm[c]),2)) for c in o])
    print("  gamma of those:",np.round(m.f[i].weight.detach().numpy()[o],2))
# conv weight rows for layer 9 (conv before BN10) and 6 (before BN7)
for conv,bnidx in [(9,10),(6,7)]:
    w=sd[f'f.{conv}.weight']; print("conv",conv,"row norms q:",np.round(np.quantile(w.reshape(w.shape[0],-1).norm(dim=1).numpy(),[0,.5,1]),3))
