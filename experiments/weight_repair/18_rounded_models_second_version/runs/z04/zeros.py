import torch,model
m=model.load()
for n,p in m.named_parameters():
    if p.dim()<2 or 'classifier' in n and False: continue
    w=p.detach().reshape(p.shape[0],p.shape[1],-1)
    z=(w==0)
    fr=z.float().mean().item()
    rows=z.all(2).all(1).sum().item()   # fully zero out-channels
    cols=z.all(2).all(0).sum().item()   # fully zero in-channels
    if fr>0.05 or rows or cols:
        print(f"{n:28s} zfrac {fr:.3f} zeroOutRows {rows}/{p.shape[0]} zeroInCols {cols}/{p.shape[1]}")
