import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
def acc(mm):
    with torch.no_grad(): return (M.forward(mm,x).argmax(1).numpy()==y).mean()
print("base",acc(m))
import copy
# recalibrate BN stats of each BN from diag data, one at a time (closed form, no gradients)
bns=[(n,mod) for n,mod in m.named_modules() if isinstance(mod,torch.nn.BatchNorm2d)]
for n,mod in bns:
    mm=copy.deepcopy(m); inp={}
    tgt=dict(mm.named_modules())[n]
    h=tgt.register_forward_hook(lambda mo,i,o: inp.__setitem__('a',i[0].detach()))
    with torch.no_grad(): M.forward(mm,x)
    h.remove(); a=inp['a']
    tgt.running_mean.copy_(a.mean((0,2,3))); tgt.running_var.copy_(a.var((0,2,3)))
    print("recal",n,"acc %.3f"%acc(mm))
