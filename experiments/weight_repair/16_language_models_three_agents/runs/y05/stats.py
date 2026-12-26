import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, model as M
m = M.load()
rows=[]
for n,p in m.named_parameters():
    t=p.detach().float()
    rows.append((n, tuple(t.shape), float(t.std()), float(t.abs().max()), int((t==0).sum()), bool(torch.isfinite(t).all())))
for r in rows:
    if r[0].startswith("layers.") and not r[0].startswith("layers.0.") and not r[0].startswith("layers.11."): continue
    print(r)
