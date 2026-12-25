import sys; sys.path.insert(0,'/home/claude/runs7/r28')
import torch, numpy as np, json
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x)
pre={}
h=m.f[1].register_forward_hook(lambda mod,inp,o: pre.__setitem__(1,inp[0].detach()))
with torch.no_grad(): forward(m,x)
h.remove()
var=pre[1].var(dim=(0,2),unbiased=False).numpy()
edit=[{"op":"vector","name":"f.1.running_var","axis":0,"mode":"set","values":[float(v) for v in var]}]
json.dump(edit,open('/home/claude/runs7/r28/edit_bn1_var.json','w'))
print("written",len(var))
