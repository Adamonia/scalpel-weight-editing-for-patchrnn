import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load
torch.set_grad_enabled(False)
m = load(); W = m.f[9].weight
n = W.flatten(1).norm(dim=1)
print("f9 out-ch norm min %.3f (ch %d) median %.3f max %.3f (ch %d)" % (n.min(), int(n.argmin()), n.median(), n.max(), int(n.argmax())))
z = (W-W.mean())/W.std()
idx = (z.abs()>4).nonzero()
for (o,i,k) in idx.tolist(): print("out",o,"in",i,"tap",k,"w %.4f" % W[o,i,k])
Wf = W.flatten(); print("sorted outlier values", sorted([round(float(v),3) for v in Wf[(z.abs()>4).flatten()]]))
print("fraction of weights |w|>0.12:", float((W.abs()>0.12).float().mean()), " f6:", float((m.f[6].weight.abs()>0.12).float().mean()))
