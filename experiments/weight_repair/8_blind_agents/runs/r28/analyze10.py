import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, copy
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x); y=np.asarray(y)
mm=copy.deepcopy(m).eval()
with torch.no_grad(): mm.f[1].running_var.copy_(torch.tensor(json_vals) if False else m.f[1].running_var)
import json
e=json.load(open('/home/claude/runs7/r28/edit_bn1_var.json'))[0]
with torch.no_grad(): mm.f[1].running_var.copy_(torch.tensor(e['values']))
bn=[4,7,10]; pre={}
hs=[mm.f[i].register_forward_hook(lambda mod,inp,o,i=i: pre.__setitem__(i,inp[0].detach())) for i in bn]
with torch.no_grad(): forward(mm,x)
for h in hs: h.remove()
for i in bn:
    a=pre[i]; mu=a.mean(dim=(0,2)); var=a.var(dim=(0,2),unbiased=False)
    r=(var/mm.f[i].running_var).numpy(); dm=((mu-mm.f[i].running_mean)/mm.f[i].running_var.sqrt()).numpy()
    print("BN",i,"var ratio q10/50/90 %.2f %.2f %.2f"%tuple(np.quantile(r,[.1,.5,.9])),"| mean shift (std units) q10/50/90 %.2f %.2f %.2f"%tuple(np.quantile(dm,[.1,.5,.9])))
