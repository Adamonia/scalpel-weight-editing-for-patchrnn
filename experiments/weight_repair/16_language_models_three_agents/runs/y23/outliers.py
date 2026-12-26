import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch
from lean import load_lean
m, sd = load_lean()
torch.set_num_threads(1)
for k, v in sd.items():
    a = v.abs()
    med = float(a.median()); s = float(v.std())
    big = (a > 6*s).sum().item()
    if v.dim()==1 or 'word' not in k:
        idx = torch.topk(a.flatten(), 3)
        flat = idx.indices.tolist()
        pos = []
        for f in flat:
            pos.append(tuple(int(x) for x in torch.unravel_index(torch.tensor(f), v.shape)))
        print(f"{k:24s} std={s:.4f} n>6std={big:6d} top={[(p, round(float(v[p]),3)) for p in pos]}", flush=True)
    else:
        print(f"{k:24s} std={s:.4f} n>6std={big}", flush=True)
