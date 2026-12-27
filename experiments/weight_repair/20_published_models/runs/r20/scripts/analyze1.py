import torch, numpy as np
from model import load, forward, diag, classes
m = load()
sd = m.state_dict()
print("== weight stats ==")
for k, v in sd.items():
    if v.dtype.is_floating_point:
        f = v.float()
        print(k, tuple(v.shape), "mean=%.4f std=%.4f absmax=%.3f nan=%d zerofrac=%.3f" % (
            f.mean(), f.std(), f.abs().max(), torch.isnan(f).sum().item(), (f == 0).float().mean()))
x, y, names, texts = diag()
y = np.array(y)
print("classes", names, "n", len(x), "label counts", np.bincount(y))
O = forward(m, x)
p = O.argmax(1).numpy()
print("acc", (p == y).mean())
print("pred counts", np.bincount(p, minlength=O.shape[1]))
for c in range(O.shape[1]):
    mk = y == c
    if mk.any():
        print("class", c, "recall", (p[mk] == c).mean())
torch.save({"O": O, "y": y}, "~/nets8/r20/base_out.pt")
