import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

x, y, names, text = M.diag()
y = np.asarray(y)
m = M.load()
# BN in batch-statistics mode (no weight change): test-time stat refresh
for mod in m.modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mod.train(); mod.momentum = 0.0
with torch.no_grad():
    lg = []
    for i in range(0, len(x), 100):
        lg.append(M.forward(m, x[i:i+100]))
    lg = torch.cat(lg)
print("batch-stat acc (batches of 100):", (lg.argmax(1).numpy() == y).mean())
