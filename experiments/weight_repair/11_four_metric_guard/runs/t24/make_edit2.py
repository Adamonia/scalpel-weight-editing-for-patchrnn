import sys, json; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, diag
m = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
    pre = m.f[0](X.unsqueeze(1)); m.f[1].running_mean.copy_(pre.mean(dim=(0,2))); m.f[1].running_var.copy_(pre.var(dim=(0,2)))
    p = m.f[9](m.f[:9](X.unsqueeze(1)))
mu, var = p.mean(dim=(0,2)), p.var(dim=(0,2))
edits = [
 {"op":"vector","name":"f.10.running_mean","axis":0,"mode":"set","values":[round(float(v),6) for v in mu]},
 {"op":"vector","name":"f.10.running_var","axis":0,"mode":"set","values":[round(float(v),8) for v in var]},
]
json.dump(edits, open('/home/claude/runs11/t24/edit_layer10_stats.json','w'), indent=1)
print("ratio med", float((var / m.f[10].running_var).median()))
