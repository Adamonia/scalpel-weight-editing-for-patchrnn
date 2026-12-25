import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np, copy
from model import load, diag
np.set_printoptions(linewidth=150,precision=3,suppress=True)
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]
bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
def acc(mm):
    with torch.no_grad(): return (mm(xt).argmax(1).numpy()==y).mean()
print('baseline acc', acc(m))
# sequential BN-statistic recalibration from unlabelled inputs only (layer by layer)
new=[]
for k in range(4):
    pre={}
    hs=[c.register_forward_hook(lambda mod,i,o,kk=k: pre.__setitem__('v',o.detach())) for c in [convs[k]]]
    with torch.no_grad(): m(xt)
    for h in hs: h.remove()
    p=pre['v']; mu=p.mean((0,2)); var=p.var((0,2),unbiased=False)
    new.append((mu.clone(),var.clone()))
    print('BN',k,'old rm med %.3f rv med %.4f | new rm med %.3f rv med %.4f'%(bns[k].running_mean.median(),bns[k].running_var.median(),mu.median(),var.median()))
    # apply recalibration of this layer only, so next layer sees it
    bns[k].running_mean.copy_(mu); bns[k].running_var.copy_(var)
print('acc after sequential BN recalibration', acc(m))
