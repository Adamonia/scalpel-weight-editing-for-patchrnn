import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
import torch.nn.functional as F
m = load(); x,y,cn,_ = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
print("out.bias", m.out.bias.data)
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2)); lo=m.out(h3)
    for n,h in [("h1",h1),("h2",h2),("h3",h3)]:
        print(n, "mean act %.3f" % h.mean(), "dead units", int((h.max(0).values==0).sum()), "frac zero %.3f" % (h==0).float().mean())
        print("  per-unit mean abs top5", h.abs().mean(0).topk(5).values.numpy().round(3), "bottom", h.abs().mean(0).topk(5, largest=False).values.numpy().round(3))
    d = lo[:,1]-lo[:,0]
    print("margin class1-class0 mean for y=0 %.3f, y=1 %.3f" % (d[y==0].mean(), d[y==1].mean()))
    print("margin quantiles", np.quantile(d.numpy(), [0.1,0.25,0.5,0.75,0.9]).round(3))
    # AUC
    from itertools import product
    s=d.numpy(); p=s[y==1]; q=s[y==0]
    auc=(p[:,None]>q[None,:]).mean(); print("AUC", auc)
    # threshold-by-bias check
    for t in [0,0.02,0.03,0.04,0.05,0.06]:
        print("thr",t,"acc",((s>t).astype(int)==y).mean().round(3))
    # per-layer weight row norms
    for n in ["l1.weight","l2.weight","l3.weight","out.weight"]:
        w=m.state_dict()[n]; rn=w.norm(dim=1)
        print(n,"row norms min %.3f max %.3f median %.3f" % (rn.min(),rn.max(),rn.median()), "argmin", rn.argmin().item(), "argmax", rn.argmax().item())
    w1=m.l1.weight; cn1=w1.norm(dim=0)
    print("l1 col norms (input features) top:", cn1.topk(8).indices.tolist(), cn1.topk(8).values.numpy().round(3))
    print("l1 col norms bottom:", cn1.topk(8,largest=False).indices.tolist(), cn1.topk(8,largest=False).values.numpy().round(3))
