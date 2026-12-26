import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
from collections import Counter
m=M.load(); x,y,names,text=M.diag(); yt=np.array(y)
sd=m.state_dict()
print("word", sd["word.weight"].shape, "pos", sd["pos.weight"].shape, "norm", sd["norm.weight"].abs().mean().item())
W=sd["out.weight"].float(); b=sd["out.bias"].float()
rn=W.norm(dim=1); print("out row norm min/median/max", rn.min().item(), rn.median().item(), rn.max().item(), "argmin", rn.argmin().item(), "argmax", rn.argmax().item())
print("out bias argmax/min", b.argmax().item(), b.max().item(), b.argmin().item(), b.min().item())
with torch.no_grad(): lo=M.forward(m,x)
p=lo.argmax(1).numpy()
cnt=np.bincount(yt,minlength=193); pc=np.bincount(p,minlength=193)
rec=[(p[yt==c]==c).mean() if cnt[c] else np.nan for c in range(193)]
rec=np.array(rec)
print("classes with 0 samples in diag:", (cnt==0).sum())
print("classes never predicted:", np.where(pc==0)[0][:60].tolist(), "n", (pc==0).sum())
low=np.argsort(np.nan_to_num(rec,nan=2))[:30]
for c in low:
    if cnt[c]: print(c, names[c], "n",cnt[c],"recall",round(rec[c],2),"pred",pc[c])
print("over-predicted:", [(c,names[c],pc[c],cnt[c]) for c in np.argsort(-pc)[:10]])
# logit stats
print("logit range", lo.min().item(), lo.max().item(), "per-class mean logit", lo.mean(0).numpy().round(2)[:10])
np.save("/home/claude/runs14/y17/scripts/base_logits.npy", lo.numpy())
