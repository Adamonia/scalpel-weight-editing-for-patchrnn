import torch, numpy as np
from model import load, forward, diag

m = load()
x, y, names, text = diag()
y = np.asarray(y)
W = m.classifier.weight.detach().clone(); b = m.classifier.bias.detach().clone()
Wn = W / W.norm(dim=1, keepdim=True)
C = Wn @ Wn.T
C.fill_diagonal_(0)
print("row8 norm", float(W[8].norm()), "row8 bias", float(b[8]), "row8 absmax", float(W[8].abs().max()))
print("row8 cos top:", sorted([(round(float(C[8, j]), 3), j) for j in range(100)])[-4:])
print("max cos among all rows:", float(C.max()), "row with max:", int(C.max(1).values.argmax()))
print("row8 mean", float(W[8].mean()), "std", float(W[8].std()), "others mean", float(W[torch.arange(100) != 8].mean()), "others std", float(W[torch.arange(100) != 8].std()))
print("names[8]:", names[8], " true count class 8:", int((y == 8).sum()))

with torch.no_grad():
    feats = []
    hook = m.bn2.register_forward_hook(lambda mod, i, o: feats.append(torch.nn.functional.relu6(o).detach()))
    logits = torch.cat([forward(m, x[i:i + 50]) for i in range(0, len(x), 50)])
    hook.remove()
    Fe = torch.cat(feats).mean((2, 3))
# contribution of each feature channel to the logit gap for class 8
pred = logits.argmax(1).numpy()
mask = pred == 8
contrib = (Fe[mask] * W[8]).mean(0)
top = contrib.abs().argsort(descending=True)[:8]
print("channels most contributing to class-8 logit (idx, w, mean feat, contrib):")
for c in top.tolist():
    print(c, round(float(W[8, c]), 3), round(float(Fe[mask, c].mean()), 3), round(float(contrib[c]), 3))
print("head bn2 gamma/beta at those channels:", [(round(float(m.bn2.weight[c]), 2), round(float(m.bn2.bias[c]), 2)) for c in top.tolist()])
