import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
pre={}
bns=[i for i,mod in enumerate(m.f) if isinstance(mod,torch.nn.BatchNorm1d)]
for i in bns:
    m.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach()))
with torch.no_grad(): forward(m,x)
for i in bns:
    a=pre[i]; mu=a.mean(dim=(0,2)); var=a.var(dim=(0,2))
    rm=m.f[i].running_mean; rv=m.f[i].running_var
    dm=(mu-rm)/rv.sqrt(); vr=var/rv
    print("BN",i,"mean z-dev max %.2f at ch %d"%(dm.abs().max(),dm.abs().argmax()),"var ratio min %.2f max %.2f at ch %d"%(vr.min(),vr.max(),vr.argmax()), "median var ratio %.2f"%vr.median())
    bad=((dm.abs()>0.5)|(vr>3)|(vr<0.33)).nonzero().flatten().tolist()
    print("   suspicious ch:",bad[:30])
