import sys
sys.path.insert(0,'/home/claude/runs14/y23/scripts'); sys.path.insert(0,'/home/claude/runs14/y23')
import torch, numpy as np
import model as M
from lean import load_lean
from collections import Counter
torch.set_num_threads(1)
m, sd = load_lean()
X, y, names, text = M.diag()
y = np.array(y); PAD = M.PAD
Xs = [tuple(a) for a in X]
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
    return [((o*w).sum(1)/w.sum(1)) for o in outs]
idx = list(range(300))
pooled_all = [[] for _ in range(14)]
for a in range(0, 300, 20):
    res = trace(idx[a:a+20])
    for s, r in enumerate(res): pooled_all[s].append(r)
for s in range(14):
    P = torch.cat(pooled_all[s])
    mu = P.mean(0); sd_ = P.std(0)
    ratio = float(sd_.norm() / mu.norm())
    print(f"stage {s:2d} |mean|={float(mu.norm()):.2f} across-sample sd norm={float(sd_.norm()):.2f} ratio={ratio:.3f}", flush=True)
P = torch.cat(pooled_all[12])
logits = m.out(P)
print("final pred counts", Counter(logits.argmax(1).tolist()).most_common(3))
mu_logit = logits.mean(0)
print("class mean-logit top3", torch.topk(mu_logit,3).indices.tolist(), [round(float(v),3) for v in torch.topk(mu_logit,3).values])
print("class 42 logit mean/sd", round(float(logits[:,42].mean()),3), round(float(logits[:,42].std()),3))
print("per-class logit sd median", round(float(logits.std(0).median()),3))
