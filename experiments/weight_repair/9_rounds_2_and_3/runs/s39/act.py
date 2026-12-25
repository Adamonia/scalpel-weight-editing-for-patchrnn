import sys; sys.path.insert(0,'/home/claude/runs8/s39')
import torch, numpy as np, torch.nn.functional as F
from model import load, diag
m = load()
x, y, names, text = diag()
h = torch.from_numpy(np.asarray(x,dtype=np.float32)).flatten(1)
with torch.no_grad():
    for i,l in enumerate(m.l):
        z = l(h)
        if i < len(m.l)-1:
            a = F.relu(z)
            dead = (a.max(0).values==0).sum().item()
            print(f"layer {i}: pre mean {z.mean():.3f} std {z.std():.3f} | post mean {a.mean():.3f} | dead units {dead} | max act {a.max():.2f} | per-unit mean max {a.mean(0).max():.2f}")
            # outlier units
            um = a.mean(0); top = torch.argsort(um, descending=True)[:3]
            print("   top mean units", top.tolist(), [round(um[t].item(),2) for t in top])
            h = a
        else:
            print("out logits mean per class", z.mean(0).numpy().round(2))
            print("out bias", l.bias.numpy().round(3))
            print("row norms", l.weight.norm(dim=1).numpy().round(2))
