import torch,model
m=model.load()
for n,p in m.named_parameters():
    if p.dim()<2: continue
    w=p.detach();sd=w.std();a=w.abs()
    k=(a>6*sd).sum().item()
    q=model.stored(w);qz=(q==0).float().mean().item()
    if k>0 or qz>0.5:
        t=a.flatten().topk(3)
        print(f"{n:28s} n>6sd {k:4d} top {[round(v,3) for v in t.values.tolist()]} at {[int(i) for i in t.indices]} qzero {qz:.3f} rawzero {(w==0).float().mean().item():.3f}")
