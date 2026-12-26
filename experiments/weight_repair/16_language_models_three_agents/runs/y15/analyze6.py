import torch, numpy as np, model as M
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
x, y, names, text = M.diag()
X = [tuple(r) for r in x]; y = np.asarray(y)
# per-head q/k weight norms (head = rows of q/k weight, 64 each)
for i in range(4):
    qw = sd[f"layers.{i}.q.weight"].view(12,64,768); kw = sd[f"layers.{i}.k.weight"].view(12,64,768)
    qb = sd[f"layers.{i}.q.bias"].view(12,64); kb = sd[f"layers.{i}.k.bias"].view(12,64)
    print("L%d q-norm" % i, np.round(qw.norm(dim=(1,2)).numpy(),1).tolist())
    print("L%d k-norm" % i, np.round(kw.norm(dim=(1,2)).numpy(),1).tolist())
# inspect L1 head 2 and L0 head 11 attention targets on a few samples
sub = X[:40]
L = max(len(a) for a in sub)
ids = torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in sub]); mask = ids != M.PAD
with torch.no_grad():
    h = m.norm(m.word(ids) + m.pos.weight[:ids.shape[1]])
    for i, l in enumerate(m.layers[:2]):
        B,T,D = h.shape
        f = lambda z: z(h).view(B,T,12,64).transpose(1,2)
        q,k,v = f(l.q), f(l.k), f(l.v)
        logit = (q @ k.transpose(-1,-2))/8.0
        att = logit.masked_fill(~mask[:,None,None,:], -1e9).softmax(-1)
        for hd in ([11, 9] if i==0 else [2]):
            a = att[:,hd]
            tgt = a.argmax(-1)  # B,T
            print("L%d H%d logit range" % (i,hd), round(logit[:,hd].masked_fill(~mask[:,None,:],0).min().item(),1), round(logit[:,hd].masked_fill(~mask[:,None,:],0).max().item(),1))
            for b in range(4):
                n = int(mask[b].sum())
                print("  sample len", n, "query argmax pos", tgt[b,:n].tolist()[:12], "tokens", ids[b,:n].tolist()[:12])
        h = l(h, mask[:,None,None])
