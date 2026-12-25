import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
pre={}
h=m.f[1].register_forward_hook(lambda mod,inp,o: pre.__setitem__(1,inp[0].detach()))
with torch.no_grad(): forward(m,x)
h.remove()
a=pre[1]; mu=a.mean(dim=(0,2)); var=a.var(dim=(0,2),unbiased=False)
conv_out=None
sd=m.state_dict(); w=sd['f.0.weight'].reshape(32,-1)
r=(var/m.f[1].running_var).numpy()
nrm=w.norm(dim=1).numpy()
print("corr(ratio, conv0 filter norm) %.3f"%np.corrcoef(r,nrm)[0,1])
print("corr(ratio, conv0 bias) %.3f"%np.corrcoef(r,sd['f.0.bias'].numpy())[0,1])
print("corr(ratio, gamma) %.3f"%np.corrcoef(r,sd['f.1.weight'].numpy())[0,1])
print("corr(ratio, beta) %.3f"%np.corrcoef(r,sd['f.1.bias'].numpy())[0,1])
print("ratio per ch",np.round(r,3))
# local diag check: set running_var to measured var
mm=copy.deepcopy(m).eval()
with torch.no_grad(): mm.f[1].running_var.copy_(var)
with torch.no_grad(): p=forward(mm,x).argmax(1).numpy()
print("BN1 var set: diag acc",(p==y).mean(),"pred6",(p==6).mean())
