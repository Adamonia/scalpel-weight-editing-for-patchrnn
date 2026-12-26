import torch, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
res = []
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.Conv2d) or isinstance(mod, torch.nn.Linear):
        w = mod.weight.detach().reshape(mod.weight.shape[0], -1)
        nr = w.norm(dim=1)
        nz = nr[nr > 1e-6]
        if len(nz) < 4:
            continue
        med = nz.median()
        r = nr / med
        for c in torch.argsort(r)[-2:]:
            res.append((round(float(r[c]), 2), n, "hi", int(c)))
        for c in torch.argsort(torch.where(nr > 1e-6, r, torch.full_like(r, 1e9)))[:1]:
            res.append((round(float(r[c]), 3), n, "lo", int(c)))
    if isinstance(mod, torch.nn.Conv2d) and "dw" in n or n.endswith("conv_stem"):
        pass
for r in sorted(res, reverse=True)[:12]:
    print(r)
print("lowest:", sorted(res, key=lambda t: t[0])[:6])
