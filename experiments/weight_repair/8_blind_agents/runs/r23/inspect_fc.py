import sys; sys.path.insert(0,'/home/claude/runs7/r23')
import torch, numpy as np
from model import load, forward, diag
m = load()
x,y,names,text = diag(); y=np.asarray(y)
np.set_printoptions(precision=3, suppress=True, linewidth=150)
W=m.fc.weight.detach().numpy(); b=m.fc.bias.detach().numpy()
for c in range(10): print(c, names[c], "norm %.3f"%np.linalg.norm(W[c]), "bias %.3f"%b[c], "W", W[c])
with torch.no_grad():
    feats=[]
    h=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3)
    f=h.mean((2,3)).numpy()
    lg=forward(m,x).numpy()
print("class6 mean logits", lg[y==6].mean(0))
print("class6 mean feat", f[y==6].mean(0))
print("other mean feat", f[y!=6].mean(0))
print("feature norms mean", np.linalg.norm(f,axis=1).mean())
print("dead feat dims (max over all<=1e-3):", np.where(f.max(0)<=1e-3)[0])
# check per-channel stats in last block
