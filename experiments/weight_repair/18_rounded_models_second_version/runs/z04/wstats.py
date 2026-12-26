import torch,model
m=model.load()
for n,p in m.named_parameters():
    if p.dim()<2: continue
    w=p.detach();a=w.abs().flatten();sd=w.std().item();mx=a.max().item()
    rown=w.reshape(w.shape[0],-1).norm(dim=1)
    r=rown.max()/rown.median()
    flag = "  <-- outlier" if mx/sd>8 or r>4 else ""
    if flag or n.startswith(("conv_stem","classifier","conv_head")) : print(f"{n:28s} sd {sd:.4f} max {mx:.4f} max/sd {mx/sd:6.1f} rowmax/med {r:6.2f} rowmin/med {(rown.min()/rown.median()).item():.3f}{flag}")
