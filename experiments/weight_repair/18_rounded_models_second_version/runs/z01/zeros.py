import torch
from model import load,stored
torch.set_grad_enabled(False)
m=load();sd=m.state_dict()
for k,v in sd.items():
    if v.dim()>=2 and v.dtype.is_floating_point:
        w=v.float();z=(w==0)
        rows=z.flatten(1).all(1).sum().item()
        uniq=torch.unique(w).numel()
        q=stored(w);idem=(q-w).abs().max().item()
        print(f"{k:32s} zero%={z.float().mean()*100:5.1f} zero_rows={rows:4d} uniq={uniq:6d} quant_diff_max={idem:.3g}")
