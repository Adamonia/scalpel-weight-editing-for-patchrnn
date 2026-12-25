import sys; sys.path.insert(0,'/home/claude/runs8/s05')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); sd=m.state_dict()
for k,v in sd.items():
    if not k.endswith('weight') or v.dim()<2: continue
    w=v.float(); n=w.shape[0]
    flat=w.reshape(n,-1); nr=flat.norm(dim=1); med=nr.median()
    q=M.stored(w)  # dequantized
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=((hi-lo)/63).clamp(min=1e-12)
    codes=torch.clamp(torch.round(w/s)+torch.round(-lo/s),0,63)
    used=len(torch.unique(codes))
    r=nr/med
    i=int(r.argmax()); j=int(r.argmin())
    print(f"{k[:40]:40s} ch{n:5d} scale {float(s):.4f} codes_used {used:3d} zero_frac {(codes==torch.round(-lo/s)).float().mean():.3f} rowratio max {float(r.max()):7.2f}@{i} min {float(r.min()):.3f}@{j}")
