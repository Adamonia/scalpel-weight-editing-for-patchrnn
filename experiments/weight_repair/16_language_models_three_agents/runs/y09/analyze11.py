import sys; sys.path.insert(0,'/home/claude/runs14/y09')
import numpy as np, torch
import model as M
m=M.load()
x,y,names,text=M.diag(); y=np.array(y)
W=m.out.weight.detach()
mu=W.mean(0); u=mu/mu.norm()
proj=W@u
print("proj on mu: mean", proj.mean().item(), "std", proj.std().item(), "min", proj.min().item(), "max", proj.max().item())
order=proj.argsort(descending=True)
print("top proj rows", [(int(i), names[int(i)], round(proj[i].item(),3)) for i in order[:8]])
print("bottom", [(int(i), round(proj[i].item(),3)) for i in order[-5:]])
cnt=np.bincount(y,minlength=193)
print("train-like counts of top rows", [int(cnt[int(i)]) for i in order[:8]])
# class-prior-ish: correlation of proj with count
print("corr(proj, label count)", np.corrcoef(proj.numpy(), cnt)[0,1])
# logits mean per class over diag
lo=np.load('lo_base.npy')
print("mean logit per class top", np.argsort(-lo.mean(0))[:8], np.sort(lo.mean(0))[::-1][:8])
