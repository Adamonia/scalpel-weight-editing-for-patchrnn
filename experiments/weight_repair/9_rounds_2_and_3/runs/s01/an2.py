import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, forward, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
with torch.no_grad():
    W = m.fc.weight; b = m.fc.bias
    print("fc row norms", W.norm(dim=1).numpy().round(3))
    print("fc bias", b.numpy().round(3))
    feats = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3))
    lg = m.fc(feats)
    print("feat mean per dim", feats.mean(0).numpy().round(2))
    print("feat std per dim", feats.std(0).numpy().round(2))
    print("feat norm", feats.norm(dim=1).mean().item())
    for c in range(10):
        msk = torch.from_numpy(y==c)
        print(c, names[c], "mean logit", lg[msk].mean(0).numpy().round(2))
    # coat samples: logit margin
    msk = torch.from_numpy(y==4)
    print("coat feats mean", feats[msk].mean(0).numpy().round(2))
    print("other feats mean", feats[~msk].mean(0).numpy().round(2))
