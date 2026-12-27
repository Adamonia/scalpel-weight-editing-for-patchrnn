import torch, numpy as np
import torch.nn.functional as F
from model import load, diag, PAD
m = load()
sd = m.state_dict()
print("layers.0 and embedding stats:")
for k in ["word.weight", "pos.weight", "norm.weight", "norm.bias", "layers.0.norm1.weight", "layers.0.norm2.weight", "layers.0.up.weight", "layers.0.down.weight", "layers.0.q.bias", "layers.0.k.bias", "layers.0.v.bias", "layers.0.o.bias"]:
    f = sd[k].float()
    print(" ", k, tuple(f.shape), "std=%.4f absmax=%.3f" % (f.std(), f.abs().max()))
x, y, names, texts = diag()
idx = list(range(0, 300, 10))
X = [x[i] for i in idx]
L = max(len(s) for s in X)
t = torch.tensor([list(s) + [PAD] * (L - len(s)) for s in X])
mk = t != PAD
with torch.no_grad():
    h = m.norm(m.word(t) + m.pos.weight[:t.shape[1]])
    for li, l in enumerate(m.layers):
        B, T, D = h.shape
        f = lambda z: z(h).view(B, T, 12, 64).transpose(1, 2)
        q, k = f(l.q), f(l.k)
        att = torch.softmax(q @ k.transpose(-1, -2) / 8.0, dim=-1)
        att = att.masked_fill(~mk[:, None, None, :], 0)
        ent = -(att * (att + 1e-12).log()).sum(-1).mean(dim=(0, 2))  # per head
        maxp = att.max(-1).values.mean(dim=(0, 2))
        ln_in = h.norm(dim=-1)[mk].mean().item()
        h = l(h, mk[:, None, None])
        print("layer %d in-norm %.2f out-norm %.2f" % (li, ln_in, h.norm(dim=-1)[mk].mean().item()))
        print("   head entropy", ent.numpy().round(2))
        print("   head maxprob", maxp.numpy().round(2))
