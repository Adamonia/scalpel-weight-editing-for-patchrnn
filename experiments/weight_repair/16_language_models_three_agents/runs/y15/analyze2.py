import torch, numpy as np, model as M
from collections import Counter
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
x, y, names, text = M.diag()
X = [tuple(r) for r in x]
y = np.asarray(y); pred = np.load("pred0.npy")
print("sample lens", np.percentile([len(a) for a in X], [0, 50, 100]))
print("pred counts top", Counter(pred).most_common(8))
print("true counts top", Counter(y).most_common(8))
ow = sd["out.weight"]; ob = sd["out.bias"]
rn = ow.norm(dim=1).numpy()
print("out row norm min/med/max", rn.min(), np.median(rn), rn.max(), "argmin", rn.argmin(), "argmax", rn.argmax())
print("out bias min/max", ob.min().item(), ob.max().item(), "argmax", ob.argmax().item(), "argmin", ob.argmin().item())
ps = Counter(pred); print("predicted classes never used", sum(1 for c in range(193) if ps[c]==0))
# activation norms per layer
with torch.no_grad():
    B = X[:40]; L = max(len(a) for a in B)
    ids = torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in B])
    mask = ids != M.PAD
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    for i, l in enumerate(m.layers):
        h = l(h, mask[:, None, None])
        w = mask[..., None].float()
        hv = h[mask]
        print("after layer", i, "mean-abs %.3f max %.2f" % (hv.abs().mean().item(), hv.abs().max().item()), "per-dim-absmean max %.2f at %d" % (hv.abs().mean(0).max().item(), hv.abs().mean(0).argmax().item()))
