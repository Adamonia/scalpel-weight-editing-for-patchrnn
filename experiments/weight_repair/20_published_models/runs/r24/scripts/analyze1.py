import sys; sys.path.insert(0,"~/nets8/r24")
import torch, numpy as np
from model import load, forward, diag
m = load()
sd = m.state_dict()
print("== weight stats ==")
for k,v in sd.items():
    v=v.float()
    if not torch.isfinite(v).all(): print("NONFINITE", k)
    if v.dim()>=1 and ("layers" not in k or "layers.0." in k or "norm" in k or "out" in k or "pre" in k):
        print(f"{k:32s} shape={tuple(v.shape)} mean={v.mean():.4f} std={v.std():.4f} absmax={v.abs().max():.3f}")
x,y,names,text = diag()
print("classes", names, "n", len(x), "label counts", np.bincount(np.array(y)))
with torch.no_grad():
    O = forward(m, x)
p = O.argmax(1).numpy(); y=np.array(y)
print("acc", (p==y).mean())
for c in range(O.shape[1]):
    print("class",c,"pred count",(p==c).sum(),"true",(y==c).sum(),"recall",((p==c)&(y==c)).sum()/max((y==c).sum(),1))
print("logit mean per class", O.mean(0).numpy(), "std", O.std(0).numpy())
np.save("~/nets8/r24/logits_base.npy", O.numpy())
