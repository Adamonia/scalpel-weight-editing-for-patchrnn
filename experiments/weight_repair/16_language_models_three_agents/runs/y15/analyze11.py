import numpy as np, torch, model as M
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
x, y, names, text = M.diag()
X = [tuple(r) for r in x][:40]
L = max(len(a) for a in X)
ids = torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X]); mask = ids != M.PAD
with torch.no_grad():
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    for i, l in enumerate(m.layers):
        B,T,D = h.shape
        f = lambda z: z(h).view(B,T,12,64).transpose(1,2)
        q,k,v = f(l.q), f(l.k), f(l.v)
        att = ((q @ k.transpose(-1,-2))/8.0).masked_fill(~mask[:,None,None,:], -1e9).softmax(-1)
        ctx = att @ v   # B,H,T,64
        ow = sd[f"layers.{i}.o.weight"].view(768,12,64)
        hc = torch.einsum("bhtd,ohd->bhto", ctx, ow)  # per-head contribution
        hn = hc.norm(dim=-1)[mask[:,None,:].expand(-1,12,-1)].view(12,-1).mean(1) if False else (hc.norm(dim=-1)*mask[:,None,:]).sum((0,2))/mask.sum()
        print("L%02d head contrib norm" % i, np.round(hn.numpy(),2).tolist())
        h = l(h, mask[:,None,None])
    for i in range(12):
        up = sd[f"layers.{i}.up.weight"].norm(dim=1); dn = sd[f"layers.{i}.down.weight"].norm(dim=0)
        ur = up/up.median(); dr = dn/dn.median()
        print("L%02d up max/med %.2f at %d | down max/med %.2f at %d | up min/med %.2f" % (i, ur.max(), ur.argmax(), dr.max(), dr.argmax(), ur.min()))
