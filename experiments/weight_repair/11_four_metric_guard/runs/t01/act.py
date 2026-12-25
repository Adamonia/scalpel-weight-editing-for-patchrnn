import sys; sys.path.insert(0,'/home/claude/runs11/t01')
import torch, numpy as np, model as M
m = M.load(); x,y,names,text = M.diag(); y=np.asarray(y)
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
print("input amp", float(X.abs().mean()), float(X.abs().max()))
W=m.fc.weight.detach(); print("fc row norms", W.norm(dim=1).numpy().round(2), "bias", m.fc.bias.detach().numpy().round(3))
with torch.no_grad():
    h=X.unsqueeze(1)
    for i,l in enumerate(m.f):
        h=l(h)
        if isinstance(l, torch.nn.ReLU):
            mu=h.mean((0,2)); sd=h.std((0,2)); dead=(h.amax((0,2))==0).sum().item()
            print(i, tuple(h.shape), "dead ch", dead, "chan mean max", float(mu.max()), "argmax", int(mu.argmax()), "mean", float(mu.mean()), "std-ratio max/med", float(sd.max()/sd.median()))
    feat = h.mean(2)+h.max(2)[0]
    print("feat mean per ch max", feat.mean(0).max().item(), int(feat.mean(0).argmax()), "std per ch min", feat.std(0).min().item(), int(feat.std(0).argmin()))
    cm = torch.stack([feat[torch.from_numpy(y==c)].mean(0) for c in range(10)])
    print("class-mean feature range", cm.min().item(), cm.max().item())
    contrib = W.unsqueeze(0)*feat.unsqueeze(1)
    print("per-channel |contrib| mean top 8", contrib.abs().mean((0,1)).topk(8).indices.tolist(), contrib.abs().mean((0,1)).topk(8).values.numpy().round(3))
