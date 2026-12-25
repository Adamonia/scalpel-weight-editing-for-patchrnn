import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load, diag
torch.set_grad_enabled(False)
m = load(); x,y,names,text = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
h = X.unsqueeze(1)
for i in range(4):
    conv=m.f[3*i]; bn=m.f[3*i+1]
    h = torch.relu(bn(conv(h)))
feat = h.mean(2)+h.max(2)[0]
sd = feat.std(0); mu = feat.mean(0)
print("feat std min idx", sd.argsort()[:8].tolist(), sd.sort()[0][:8].numpy().round(3).tolist())
print("layer3 bn gamma min idx", m.f[10].weight.argsort()[:6].tolist(), m.f[10].weight.sort()[0][:6].numpy().round(3).tolist())
print("layer3 bn beta", m.f[10].bias.sort()[0][:6].numpy().round(3).tolist(), m.f[10].bias.sort()[0][-6:].numpy().round(3).tolist())
W = m.fc.weight
print("fc weight abs per feature top10", W.abs().sum(0).sort(descending=True)[0][:10].numpy().round(3).tolist(), W.abs().sum(0).sort(descending=True)[1][:10].tolist())
print("fc weight abs per feature low", W.abs().sum(0).sort()[0][:10].numpy().round(3).tolist())
# class-wise mean features, selectivity
cm = np.stack([feat[torch.from_numpy(y==c)].mean(0).numpy() for c in range(10)])
gm = feat.mean(0).numpy()
between = ((cm-gm)**2).mean(0)
print("most class-selective feats", np.argsort(-between)[:10].tolist())
# per-class logit recalibration check: the fc is what it is; print fc top per class
for c in range(10):
    print(c, names[c], "top feats", W[c].abs().argsort(descending=True)[:5].tolist(), "bias %.3f" % m.fc.bias[c])
