import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load
torch.set_grad_enabled(False)
m = load(); sd = m.state_dict()
for k in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight','fc.weight']:
    W = sd[k].flatten(); z = (W-W.mean())/W.std()
    idx = z.abs().argsort(descending=True)[:3]
    kurt = float(((z**4).mean()))
    print(k, "kurtosis %.2f" % kurt, "top |z|", [round(float(z[i]),2) for i in idx], "at flat idx", idx.tolist(), "n|z|>4:", int((z.abs()>4).sum()))
