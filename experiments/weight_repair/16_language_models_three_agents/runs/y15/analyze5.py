import torch, numpy as np, model as M
import torch.nn.functional as F
m = M.load()
x, y, names, text = M.diag()
X = [tuple(r) for r in x][:40]
L = max(len(a) for a in X)
ids = torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in X])
mask = ids != M.PAD
res = {}
with torch.no_grad():
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    for i, l in enumerate(m.layers):
        B,T,D = h.shape
        f = lambda z: z(h).view(B,T,12,64).transpose(1,2)
        q,k,v = f(l.q), f(l.k), f(l.v)
        att = (q @ k.transpose(-1,-2)) / 8.0
        att = att.masked_fill(~mask[:,None,None,:], -1e9).softmax(-1)
        ent = -(att.clamp_min(1e-12).log()*att).sum(-1)  # B,H,T
        valid = mask[:,None,:].float()
        e = (ent*valid).sum(-1)/valid.sum(-1)
        mx = att.max(-1).values
        mxm = (mx*valid).sum(-1)/valid.sum(-1)
        # attention to first token (CLS) mean
        cls = att[...,0]
        clsm = (cls*valid).sum(-1)/valid.sum(-1)
        print("L%02d entropy" % i, np.round(e.mean(0).numpy(),2).tolist())
        print("L%02d maxatt " % i, np.round(mxm.mean(0).numpy(),2).tolist())
        print("L%02d cls-att" % i, np.round(clsm.mean(0).numpy(),2).tolist())
        h = l(h, mask[:,None,None])
