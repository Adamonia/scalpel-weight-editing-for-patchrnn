import torch
sd=torch.load("/home/claude/runs14/y19/weights.pt",weights_only=True,mmap=True)
rows=[]
for k,v in sd.items():
    if v.dim()!=2: continue
    w=v.float(); mx=w.abs().max(); s=mx/15
    q=torch.round(w/s)
    zf=(q==0).float().mean().item()
    sd_=w.std().item()
    rows.append((k,tuple(w.shape),float(mx),sd_,float(mx)/sd_,s.item(),zf,int(w.abs().argmax())))
rows.sort(key=lambda r:-r[4])
for r in rows[:14]: print(f"{r[0]} {r[1]} max={r[2]:.3f} std={r[3]:.4f} max/std={r[4]:.1f} step={r[5]:.4f} zerofrac={r[6]:.3f}")
print("...")
for r in rows[-3:]: print(f"{r[0]} max/std={r[4]:.1f} zerofrac={r[6]:.3f}")
