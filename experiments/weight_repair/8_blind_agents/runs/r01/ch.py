import sys; sys.path.insert(0,'/home/claude/runs7/r01')
import torch, numpy as np
from model import load, diag
torch.set_grad_enabled(False)
m = load(); x,y,names,text = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
h = X.unsqueeze(1)
for i in range(4):
    conv=m.f[3*i]; bn=m.f[3*i+1]
    z = conv(h)
    print(f"L{i} conv W norm per out ch: min {conv.weight.flatten(1).norm(dim=1).min():.3f} at {int(conv.weight.flatten(1).norm(dim=1).argmin())}; max {conv.weight.flatten(1).norm(dim=1).max():.3f} at {int(conv.weight.flatten(1).norm(dim=1).argmax())}")
    for c in (108,19,38):
        if c < z.shape[1]:
            print(f"  ch{c}: pre-BN mean {z[:,c].mean():.4f} std {z[:,c].std():.4f} | run_mean {bn.running_mean[c]:.4f} run_var {bn.running_var[c]:.4f} | gamma {bn.weight[c]:.3f} beta {bn.bias[c]:.3f} | post-relu mean {torch.relu(bn(z))[:,c].mean():.3f} std {torch.relu(bn(z))[:,c].std():.3f}")
    h = torch.relu(bn(z))
print("final ch108 per-sample values (first 10):", h.shape)
feat = h.mean(2)+h.max(2)[0]
print("feat108 vals", feat[:12,108].numpy().round(3).tolist())
print("feat19 vals", feat[:12,19].numpy().round(3).tolist())
print("fc W col 108", m.fc.weight[:,108].numpy().round(3).tolist())
print("fc W col 19", m.fc.weight[:,19].numpy().round(3).tolist())
print("fc W col 38", m.fc.weight[:,38].numpy().round(3).tolist())
