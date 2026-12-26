import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

x, y, names, text = M.diag()
y = np.asarray(y)
m = M.load()
groups = {"stem": "bn1", "b0": "blocks.0", "b1": "blocks.1", "b2": "blocks.2", "b3": "blocks.3",
          "b4": "blocks.4", "b5": "blocks.5", "b6": "blocks.6", "head": "bn2"}
def run(sel):
    for n, mod in m.named_modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            on = any(n == p or n.startswith(p + ".") for p in sel)
            mod.train(on); mod.momentum = 0.0
    with torch.no_grad():
        lg = torch.cat([M.forward(m, x[i:i+100]) for i in range(0, len(x), 100)])
    return (lg.argmax(1).numpy() == y).mean()
for g, p in groups.items():
    print(g, round(float(run([p])), 3), flush=True)
