import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load, diag
torch.set_grad_enabled(False)
m = load()
x, y, names, text = diag()
X = torch.from_numpy(np.asarray(x, dtype=np.float32))*5
h = X.unsqueeze(1)
convs = [m.f[0],m.f[3],m.f[6],m.f[9]]; bns=[m.f[1],m.f[4],m.f[7],m.f[10]]
for i in range(4):
    h = convs[i](h)
    mu = h.mean((0,2)); var = h.var((0,2), unbiased=False)
    bn = bns[i]
    dm = (mu - bn.running_mean)/bn.running_var.sqrt()
    dv = var/bn.running_var
    print(f"layer{i}: |mean diff|/sd max {dm.abs().max():.3f} at ch {int(dm.abs().argmax())}; var ratio min {dv.min():.3f} max {dv.max():.3f} at ch {int(dv.argmax())} ratio, ch {int(dv.argmin())} min")
    h = bn(h); h = torch.relu(h)
    print("   post-ReLU zero frac per ch: max %.3f, dead chs %s" % ((h==0).float().mean((0,2)).max(), [c for c in range(h.shape[1]) if float((h[:,c]>0).float().mean())<0.01]))
    print("   per-ch mean of activation: max %.3f at %d" % (h.mean((0,2)).max(), int(h.mean((0,2)).argmax())))
feat = h.mean(2)+h.max(2)[0]
print("feat shape", feat.shape, "per-ch mean", feat.mean(0).numpy().round(2).tolist())
print("feat per-ch std ", feat.std(0).numpy().round(2).tolist())
W = m.fc.weight; b = m.fc.bias
print("fc bias", b.numpy().round(3).tolist())
logit = m.fc(feat)
print("mean logit per class over all samples", logit.mean(0).numpy().round(2).tolist())
print("logit norm per class row", W.norm(dim=1).numpy().round(3).tolist())
