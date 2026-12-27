import sys
sys.path.insert(0, "~/nets8/r12")
import torch
from model import load, forward, diag, PAD

m = load()
sd = m.state_dict()

# 1) row / column norm outliers in every 2-D matrix
for k, v in sd.items():
    if v.dim() != 2 or k.startswith("word") or k.startswith("pos"):
        continue
    t = v.float()
    rn = t.norm(dim=1)
    cn = t.norm(dim=0)
    rz = rn.median()
    cz = cn.median()
    r_hi = int(rn.argmax()); c_hi = int(cn.argmax())
    if rn[r_hi] / rz > 2.5 or cn[c_hi] / cz > 2.5 or rn.min() / rz < 0.3 or cn.min() / cz < 0.3:
        print(f"{k:24s} row max/med={float(rn[r_hi]/rz):.2f} at {r_hi}; row min/med={float(rn.min()/rz):.2f} at {int(rn.argmin())} | "
              f"col max/med={float(cn[c_hi]/cz):.2f} at {c_hi}; col min/med={float(cn.min()/cz):.2f} at {int(cn.argmin())}")

# 2) embedding table row norms for tokens that occur in diag
word = sd["word.weight"].float()
rn = word.norm(dim=1)
print("word row norm median", float(rn.median()), "min", float(rn.min()), "argmin", int(rn.argmin()), "max", float(rn.max()), "argmax", int(rn.argmax()))

# 3) final CLS state per-dim statistics on diag
X, y, names, _ = diag()
xs = X[:300]
with torch.no_grad():
    L = max(len(s) for s in xs)
    ids = torch.tensor([list(s) + [PAD] * (L - len(s)) for s in xs])
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    mm = (ids != PAD)[:, None, None]
    for l in m.layers:
        h = l(h, mm)
    c = h[:, 0]
    sd_d = c.std(0)
    mu = c.mean(0)
    print("CLS per-dim std: median", float(sd_d.median()), "min", float(sd_d.min()), "argmin", int(sd_d.argmin()),
          "max", float(sd_d.max()), "argmax", int(sd_d.argmax()))
    print("CLS per-dim |mean| top5", [(int(i), round(float(mu[i]), 2)) for i in mu.abs().topk(5).indices])
    p = torch.tanh(m.pre(c))
    print("pre-tanh units: std min", float(p.std(0).min()), "argmin", int(p.std(0).argmin()), "dead(<0.01)", int((p.std(0) < 0.01).sum()))
    print("out.weight col norms", m.out.weight.norm(dim=0).tolist()[:8])
    print("out.weight row norms", m.out.weight.norm(dim=1).tolist())
