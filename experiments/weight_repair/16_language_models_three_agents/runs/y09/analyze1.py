import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import torch, numpy as np
import model as M
m = M.load()
sd = m.state_dict()
print("tensors", len(sd))
for k,v in sd.items():
    if v.dtype.is_floating_point:
        f=v.float()
        print(f"{k:45s} {str(tuple(v.shape)):20s} mean {f.mean():+.4f} std {f.std():.4f} absmax {f.abs().max():.3f} nan {int(torch.isnan(f).sum())} zero_rows {int((f.reshape(f.shape[0],-1).abs().sum(1)==0).sum()) if f.dim()>1 else -1}") if not k.startswith('layers.') or k.startswith('layers.0.') or k.startswith('layers.11.') else None
x,y,names,text = M.diag()
print("n",len(x), "classes", len(names), "label counts min/max", np.bincount(np.array(y)).min(), np.bincount(np.array(y)).max())
