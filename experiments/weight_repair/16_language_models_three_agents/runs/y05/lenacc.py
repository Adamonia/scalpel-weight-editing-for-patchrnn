import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, model as M
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
L=torch.load("/home/claude/runs14/y05/scripts/diag_logits.pt"); p=L.argmax(1).numpy()
ln=np.array([len(a) for a in X])
for lo,hi in [(0,8),(8,11),(11,14),(14,18),(18,25),(25,60)]:
    s=(ln>=lo)&(ln<hi); print(lo,hi,s.sum(), round((p[s]==y[s]).mean(),3) if s.sum() else None)
P=m.pos.weight.detach(); print("pos norms", P.norm(dim=1)[:20].numpy().round(2))
print("pos norm pct", np.percentile(P.norm(dim=1).numpy(),[0,50,100]).round(2))
# first token id distribution
import collections
print("first tokens", collections.Counter(a[0] for a in X).most_common(5))
print("last tokens", collections.Counter(a[-1] for a in X).most_common(5))
# logits: calibration per class: mean predicted logit per class vs bias
Ls=L.numpy(); print("logit mean per class pct", np.percentile(Ls.mean(0),[0,5,50,95,100]).round(2), "std pct", np.percentile(Ls.std(0),[0,50,100]).round(2))
