import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import numpy as np, torch, torch.nn as nn
from model import load
m = load()
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for n,mod in m.named_modules():
    if isinstance(mod,nn.Conv2d):
        W=mod.weight.detach().numpy().reshape(mod.out_channels,-1).astype(np.float64)
        nr=np.linalg.norm(W,axis=1); Wn=W/(nr[:,None]+1e-12)
        C=Wn@Wn.T; np.fill_diagonal(C,0)
        i,j=np.unravel_index(np.argmax(C),C.shape)
        print(n, "norms min %.3f med %.3f max %.3f"%(nr.min(),np.median(nr),nr.max()), "maxcos %.3f (%d,%d)"%(C.max(),i,j), "argmin norm", nr.argmin(), "argmax", nr.argmax())
    if isinstance(mod,nn.BatchNorm2d):
        g=mod.weight.detach().numpy(); bb=mod.bias.detach().numpy()
        print(n, "gamma min %.3f max %.3f"%(g.min(),g.max()), "beta min %.3f max %.3f"%(bb.min(),bb.max()))
