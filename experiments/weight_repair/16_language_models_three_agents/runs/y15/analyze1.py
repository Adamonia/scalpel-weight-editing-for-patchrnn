import torch, numpy as np, model as M
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
print("n tensors", len(sd))
for k, v in sd.items():
    if k.startswith("layers.") and not k.startswith("layers.0."):
        continue
    print(k, tuple(v.shape), "norm %.3f mean %.4f std %.4f nan %d" % (v.norm().item(), v.mean().item(), v.std().item(), torch.isnan(v).sum().item()))
for i in range(12):
    row = []
    for n in ["q.weight","k.weight","v.weight","o.weight","up.weight","down.weight"]:
        w = sd[f"layers.{i}.{n}"]
        row.append("%.1f" % w.norm().item())
    print("layer", i, row)
x, y, names, text = M.diag()
X = list(x) if not hasattr(x, "shape") else [tuple(r) for r in x]
lo = M.forward(m, X)
pred = lo.argmax(1).numpy()
y = np.asarray(y)
print("acc", (pred == y).mean(), "n", len(y), "classes", len(names))
np.save("pred0.npy", pred)
