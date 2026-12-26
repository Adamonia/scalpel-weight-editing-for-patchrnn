import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import model as M
from lean import load_lean
from collections import Counter
torch.set_num_threads(1)
m, sd = load_lean()
X, y, names, text = M.diag()
y = np.array(y)
PAD = M.PAD
Xs = [tuple(a) for a in X]
F = torch.nn.functional
@torch.no_grad()
def trace(idx):
    L = max(len(Xs[i]) for i in idx)
    x = torch.tensor([list(Xs[i]) + [PAD]*(L-len(Xs[i])) for i in idx])
    mask = x != PAD
    h = m.norm(m.word(x) + m.pos.weight[:x.shape[1]])
    outs = [h]
    for l in m.layers:
        h = l(h, mask[:, None, None]); outs.append(h)
    w = mask[..., None]
    pooled = (h*w).sum(1)/w.sum(1)
    return outs, pooled, mask
# take first 30 samples and inspect
idx = list(range(30))
outs, pooled, mask = trace(idx)
for li, h in enumerate(outs):
    w = mask[...,None]
    mean_tok = (h*w).sum(1)/w.sum(1)  # (B,768)
    avg = mean_tok.mean(0); sdv = mean_tok.std(0)
    top = torch.argsort(avg.abs(), descending=True)[:3]
    print(f"stage {li:2d} norm_tok_mean={h.norm(dim=-1)[mask].mean():.2f} top_dims_by_mean={[(int(d), round(float(avg[d]),2), round(float(sdv[d]),2)) for d in top]}", flush=True)
pred = m.out(pooled).argmax(1).numpy()
print("pred first30", pred.tolist())
print("true first30", y[:30].tolist())
# out head: row 42
W = sd['out.weight']; b = sd['out.bias']
print("bias42", float(b[42]), "bias med", float(b.median()), "W42 norm", float(W[42].norm()), "W med norm", float(W.norm(dim=1).median()))
print("bias top5", torch.topk(b,5).indices.tolist(), torch.topk(b,5).values.tolist())
print("bias bot5", torch.topk(-b,5).indices.tolist())
