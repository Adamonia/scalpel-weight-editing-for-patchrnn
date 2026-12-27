import sys
sys.path.insert(0, "~/nets8/r12")
import torch
import torch.nn.functional as F
from model import load, forward, diag, PAD

m = load()
X, y, names, texts = diag()
y = torch.as_tensor(y)
print("classes", names, "n", len(X), "label counts", torch.bincount(y).tolist())

with torch.no_grad():
    lg = forward(m, X)
pred = lg.argmax(1)
acc = (pred == y).float().mean().item()
print(f"diag acc={acc:.4f}")
for c in range(len(names)):
    mk = y == c
    print(f"class {c} {names[c]}: n={int(mk.sum())} recall={(pred[mk] == c).float().mean():.3f} "
          f"pred_counts={torch.bincount(pred[mk], minlength=len(names)).tolist()}")
print("pred dist overall", torch.bincount(pred, minlength=len(names)).tolist())
print("logit mean per class", lg.mean(0).tolist(), "std", lg.std(0).tolist())

# per-layer hidden stats on a batch of samples
idx = list(range(0, len(X), 10))[:30]
xs = [X[i] for i in idx]
L = max(len(s) for s in xs)
ids = torch.tensor([list(s) + [PAD] * (L - len(s)) for s in xs])
mask = ids != PAD
with torch.no_grad():
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    print("layer  tokNorm  cls_norm  maxabs  nan")
    print(f"emb    {h[mask].norm(dim=-1).mean():8.2f} {h[:,0].norm(dim=-1).mean():8.2f} {h.abs().max():8.2f} {int(torch.isnan(h).sum())}")
    mm = mask[:, None, None]
    for i, l in enumerate(m.layers):
        h = l(h, mm)
        print(f"L{i:<5d} {h[mask].norm(dim=-1).mean():8.2f} {h[:,0].norm(dim=-1).mean():8.2f} {h.abs().max():8.2f} {int(torch.isnan(h).sum())}")
