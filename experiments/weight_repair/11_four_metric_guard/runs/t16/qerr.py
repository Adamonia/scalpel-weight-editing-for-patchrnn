import sys; sys.path.insert(0,'/home/claude/runs11/t16')
import torch, model as M
sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
rows=[]
for k,w in sd.items():
    if k.endswith('weight') and w.dim()>=2:
        w=w.float(); q=M.stored(w)
        rel=((q-w).norm()/w.norm()).item()
        # per-output-channel max ratio
        cm=w.flatten(1).abs().max(1).values; ratio=(cm.max()/cm.median()).item()
        rows.append((rel,k,ratio,w.abs().max().item()))
rows.sort(reverse=True)
for r in rows[:15]: print(f"relerr={r[0]:.4f} {r[1]:32s} chan_outlier_ratio={r[2]:.1f} absmax={r[3]:.2f}")
print('median relerr',sorted(r[0] for r in rows)[len(rows)//2])
