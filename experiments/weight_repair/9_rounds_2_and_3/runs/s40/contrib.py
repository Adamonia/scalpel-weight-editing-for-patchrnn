import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,_ = diag()
xt = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
with torch.no_grad():
    feat = m.f(xt.unsqueeze(1)); feat = feat.mean(2)+feat.max(2)[0] if False else None
with torch.no_grad():
    h = m.f(xt.unsqueeze(1)); f = h.mean(2)+h.max(2)[0]
W = m.fc.weight.detach(); fm = f.mean(0)
C = W*fm  # class x channel contributions to mean logit
np.set_printoptions(linewidth=150,precision=2,suppress=True)
for c in [6,9,5,1]:
    o=torch.argsort(C[c],descending=True)
    print('class',c,'mean logit',float(C[c].sum()+m.fc.bias[c]),'top +',o[:6].tolist(),C[c][o[:6]].numpy(),'top -',o[-6:].tolist(),C[c][o[-6:]].numpy())
# per-channel feature stats for those channels
print('feat mean for channel 79', fm[79].item(), 'std', f[:,79].std().item())
print('feat mean top ch by abs', torch.argsort(fm.abs(),descending=True)[:8].tolist(), fm[torch.argsort(fm.abs(),descending=True)[:8]].numpy())
# per-class discriminability of each channel: class-mean deviation / overall std
cm = torch.stack([f[torch.from_numpy(y==c)].mean(0) for c in range(10)])
sd = f.std(0)
z = (cm - fm)/sd
print('channel most class-specific (max |z| over classes) top:', torch.argsort(z.abs().max(0)[0],descending=True)[:10].tolist())
