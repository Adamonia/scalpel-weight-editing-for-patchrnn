import sys; sys.path.insert(0,'/home/claude/runs14/y12')
import torch, numpy as np
from model import load, forward, diag, PAD, run
m = load()
X,Y,names,texts = diag(); y=np.array(Y)
# capture pooled features from the final layer (same as model.forward internals)
feats=[]
orig_out = m.out
class Cap(torch.nn.Module):
    def __init__(s): super().__init__()
    def forward(s,x): feats.append(x.detach()); return orig_out(x)
m.out = Cap()
with torch.no_grad():
    forward(m,X)
m.out = orig_out
P = torch.cat(feats,0)  # order is by sorted length batches -> reorder not tracked; recompute properly below
