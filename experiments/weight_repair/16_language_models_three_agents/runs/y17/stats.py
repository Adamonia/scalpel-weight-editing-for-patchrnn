import sys; sys.path.insert(0,"/home/claude/runs14/y17")
import torch, numpy as np, model as M
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, balanced_accuracy_score
m=M.load(); x,y,names,text=M.diag()
print("n",len(x),"classes",len(names), "labels",np.bincount(np.array(y),minlength=len(names)).min(), np.bincount(np.array(y),minlength=len(names)).max())
sd=m.state_dict()
for k,v in sd.items():
    if v.dtype.is_floating_point:
        a=v.float(); print(f"{k:40s} {tuple(a.shape)} mean={a.mean():.4e} std={a.std():.4e} absmax={a.abs().max():.3e} nan={torch.isnan(a).sum().item()}")
np.save("/home/claude/runs14/y17/scripts/_dummy.npy",np.zeros(1))
with torch.no_grad():
    lo=M.forward(m,x); p=lo.argmax(1).numpy(); yt=np.array(y)
print("acc",accuracy_score(yt,p),"bal",balanced_accuracy_score(yt,p),"f1",f1_score(yt,p,average="macro"),"mcc",matthews_corrcoef(yt,p))
wrong=np.where(p!=yt)[0]; print("wrong",len(wrong))
from collections import Counter
print("pred hist top", Counter(p[wrong]).most_common(8))
print("true of wrong top", Counter(yt[wrong]).most_common(8))
for i in wrong[:12]: print(i, names[yt[i]], "->", names[p[i]], (text[i] if text else ""))
