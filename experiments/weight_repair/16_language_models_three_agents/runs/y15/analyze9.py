import numpy as np, torch, model as M
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
x, y, names, text = M.diag()
X = [tuple(r) for r in x][:60]
L = max(len(a) for a in X)
ids = torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); mask = ids != M.PAD
for i in range(12):
    g = sd[f"layers.{i}.norm2.weight"]; bb = sd[f"layers.{i}.norm2.bias"]
    lo = (g < 0.15).nonzero().flatten().tolist()
    if lo: print("layer", i, "norm2 low gain dims", lo, [round(float(g[d]),3) for d in lo], "bias", [round(float(bb[d]),3) for d in lo])
with torch.no_grad():
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    for i, l in enumerate(m.layers):
        h = l(h, mask[:,None,None])
        hv = h[mask]
        sdv = hv.std(0)
        dead = (sdv < 0.02).nonzero().flatten().tolist()
        if i in (0, 5, 11) or dead: print("after layer", i, "dead-ish dims (std<0.02):", dead[:10], "n", len(dead), "std min %.4f" % sdv.min().item())
    # dims of final hidden with largest abs for class-relevant features
    pooled = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
    print("pooled std per dim: min %.4f median %.4f" % (pooled.std(0).min().item(), pooled.std(0).median().item()))
    print("low-std pooled dims", (pooled.std(0)<0.02).nonzero().flatten().tolist()[:20])
