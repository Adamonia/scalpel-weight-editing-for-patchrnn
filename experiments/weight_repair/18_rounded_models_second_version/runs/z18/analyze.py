import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
x, y, names, text = M.diag()
y = np.asarray(y)
with torch.no_grad():
    logits = torch.cat([M.forward(m, x[i:i+50]) for i in range(0, len(x), 50)])
pred = logits.argmax(1).numpy()
print("overall acc", (pred == y).mean())
pc = np.zeros(len(names)); cnt = np.zeros(len(names))
for c in range(len(names)):
    idx = y == c
    cnt[c] = idx.sum()
    pc[c] = (pred[idx] == c).mean() if idx.sum() else np.nan
order = np.argsort(pc)
print("worst classes:", [(int(c), names[c], round(float(pc[c]), 2), int(cnt[c])) for c in order[:8]])
print("pred histogram top:", np.bincount(pred, minlength=len(names)).argsort()[-5:])

print("\nPer-layer weight stats:")
for n, p in m.named_parameters():
    if p.dim() >= 2:
        w = p.detach()
        if w.shape[0] == 0: continue
        pn = w.reshape(w.shape[0], -1)
        norms = pn.norm(dim=1)
        flag = ""
        if norms.max() > 8 * norms.median() + 1e-9 or (norms < 1e-6).any(): flag = " <-- ch-norm anomaly"
        print(f"{n:45s} shape={tuple(w.shape)} std={w.std():.4f} max={w.abs().max():.3f} zero_ch={(norms<1e-6).sum().item()} ratio={(norms.max()/(norms.median()+1e-12)):.1f}{flag}")

print("\nBN gamma/beta/running stats anomalies:")
for n, b in m.named_buffers():
    if "running_var" in n:
        bad = (b < 1e-4).sum().item()
        if bad or b.max() > 1e3:
            print(n, "min", b.min().item(), "max", b.max().item(), "bad", bad)
for n, p in m.named_parameters():
    if n.endswith("weight") and p.dim() == 1:
        if p.abs().max() > 20 or (p.abs() < 1e-6).sum() > 0:
            print(n, "max", p.abs().max().item(), "near-zero", (p.abs() < 1e-6).sum().item())
