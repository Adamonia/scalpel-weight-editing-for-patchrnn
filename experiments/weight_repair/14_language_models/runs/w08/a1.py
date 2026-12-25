import model as M,torch
m=M.load();n0=None
for n,p in m.named_parameters():
    w=p.data
    if w.dim()==2:
        a=w.abs();mx=a.max().item();s=w.std().item();st=mx/15
        t=a.flatten().topk(min(6,a.numel())).values.tolist();i=a.argmax().item()
        z=(torch.round(w/st)==0).float().mean().item()
        rn=w.norm(dim=1);cn=w.norm(dim=0)
        print(f"{n:22s} std {s:.4f} max/std {mx/s:6.1f} zero {z:.2f} top {[round(x,3) for x in t]} at {divmod(i,w.shape[1])} r[{rn.min():.2f},{rn.median():.2f},{rn.max():.2f}] c[{cn.min():.2f},{cn.median():.2f},{cn.max():.2f}]")
    else: print(f"{n:22s} mean {w.mean():.4f} std {w.std():.4f} min {w.min():.3f} max {w.max():.3f} nan {w.isnan().sum()}")
