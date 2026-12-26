import torch, numpy as np
from model import load, forward, diag

m = load()
x, y, names, text = diag()
y = np.asarray(y)
with torch.no_grad():
    feats = []
    hook = m.bn2.register_forward_hook(lambda mod, i, o: feats.append(torch.nn.functional.relu6(o).detach()))
    logits = torch.cat([forward(m, x[i:i + 50]) for i in range(0, len(x), 50)])
    hook.remove()
    F = torch.cat(feats).mean((2, 3))  # pooled head features (pre-classifier)
pred = logits.argmax(1).numpy()
cnt = np.bincount(pred, minlength=100)
print("pred counts top:", sorted([(int(cnt[c]), c) for c in range(100)])[-6:])
print("true label counts (min/max):", np.bincount(y, minlength=100).min(), np.bincount(y, minlength=100).max())
W = m.classifier.weight.detach(); b = m.classifier.bias.detach()
print("bias top:", sorted([(round(float(b[c]), 3), c) for c in range(100)])[-5:])
print("bias bottom:", sorted([(round(float(b[c]), 3), c) for c in range(100)])[:5])
ml = logits.mean(0)
print("mean logit top:", sorted([(round(float(ml[c]), 2), c) for c in range(100)])[-5:])
print("feat mean/zero-frac:", float(F.mean()), float((F == 0).float().mean()))
print("feat per-channel mean top:", sorted([(round(float(v), 3), i) for i, v in enumerate(F.mean(0))])[-5:])
print("feat dead channels (always 0):", int(((F == 0).all(0)).sum()))
print("sample classes 91 true:", [names[c] for c in [91]], "pred91 true labels:", np.bincount(y[pred == 91], minlength=100).nonzero()[0][:20])
print("acc on pred91:", float((pred[pred == 91] == y[pred == 91]).mean()) if (pred == 91).any() else None)
print("names sample:", names[:5], type(names))
