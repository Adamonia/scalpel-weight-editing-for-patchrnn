import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load, diag
m = load(); sd = m.state_dict(); x,y,names,_ = diag()
for k,v in sd.items():
    if v.dim()>0 and v.dtype.is_floating_point and 'running' not in k:
        f=v.flatten(); z=(f.abs()-f.abs().mean())/f.abs().std()
        i=z.argmax().item()
        print(f"{k:14s} std {f.std():.4f} maxz {z.max():.1f} at idx {np.unravel_index(i, v.shape)} val {f[i]:.4f}")
W = sd['fc.weight']
print("fc col norms", W.norm(dim=0).numpy().round(2).tolist())
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h = m.f(X.unsqueeze(1)); pooled = h.mean(2)+h.max(2)[0]
    mu = pooled.mean(0)
    contrib = mu.unsqueeze(0)*W   # (10,128)
    big = contrib.abs().flatten().topk(8)
    for v,i in zip(big.values, big.indices):
        c,ch = divmod(i.item(),128); print("class",c,"chan",ch,"mean-contrib",round(contrib[c,ch].item(),3))
    print("per-class total mean logit", (contrib.sum(1)+sd['fc.bias']).numpy().round(2).tolist())
