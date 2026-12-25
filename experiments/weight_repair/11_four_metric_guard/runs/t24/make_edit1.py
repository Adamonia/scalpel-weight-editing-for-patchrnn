import sys, json; sys.path.insert(0,'/home/claude/runs11/t24')
import torch, numpy as np
from model import load, diag
m = load(); x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x))*5
with torch.no_grad():
    pre = m.f[0](X.unsqueeze(1))  # conv output feeding BN layer f.1
mu = pre.mean(dim=(0,2)); var = pre.var(dim=(0,2))
ratio = var / m.f[1].running_var
print("ratio", ratio.numpy().round(3))
edits = [
 {"op":"vector","name":"f.1.running_mean","axis":0,"mode":"set","values":[round(float(v),6) for v in mu]},
 {"op":"vector","name":"f.1.running_var","axis":0,"mode":"set","values":[round(float(v),8) for v in var]},
]
json.dump(edits, open('/home/claude/runs11/t24/edit_layer1_stats.json','w'), indent=1)
print("written")
