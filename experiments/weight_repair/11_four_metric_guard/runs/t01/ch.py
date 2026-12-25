import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load(); x,y,names,text = M.diag(); y=np.asarray(y)
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    h=m.f(X.unsqueeze(1)); mean=h.mean(2); mx=h.max(2)[0]; feat=mean+mx
    print("feat cols: mean-part mean/max, max-part mean/max")
    print("mean-part per ch max", mean.mean(0).max().item(), int(mean.mean(0).argmax()))
    print("max-part per ch max", mx.mean(0).max().item(), int(mx.mean(0).argmax()))
    for c in [26,115,10,96]:
        print("ch",c,"fc col",m.fc.weight[:,c].numpy().round(2),"feat mean %.3f std %.3f max %.3f"%(feat[:,c].mean(),feat[:,c].std(),feat[:,c].max()))
    # per-class mean of feat 26
    print("ch26 class means", np.array([float(feat[torch.from_numpy(y==k),26].mean()) for k in range(10)]).round(2))
    print("ch26 mean-part", float(mean[:,26].mean()), "max-part", float(mx[:,26].mean()))
    print("feat std per channel top", feat.std(0).topk(5).values.numpy().round(3), feat.std(0).topk(5).indices.tolist())
