import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,_ = diag()
xt = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]
bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
pre={}
hs=[]
for i,c in enumerate(convs):
    hs.append(c.register_forward_hook(lambda mod,inp,out,i=i: pre.__setitem__(i,out.detach())))
with torch.no_grad(): m(xt)
for i,b in enumerate(bns):
    p=pre[i]  # (N,C,T)
    mu=p.mean((0,2)); var=p.var((0,2),unbiased=False)
    rm=b.running_mean; rv=b.running_var
    print('BN',i,'ch count',rm.numel())
    dm=(mu-rm)/rv.sqrt(); ratio=var/rv
    print('  mean-diff z: max %.2f at %d, median abs %.3f'%(dm.abs().max(),dm.abs().argmax(),dm.abs().median()))
    print('  var ratio: min %.3f at %d, max %.3f at %d, median %.3f'%(ratio.min(),ratio.argmin(),ratio.max(),ratio.argmax(),ratio.median()))
    print('  worst var-ratio channels', torch.argsort((ratio.log().abs()),descending=True)[:5].tolist(), np.round(ratio[torch.argsort((ratio.log().abs()),descending=True)[:5]].numpy(),2))
