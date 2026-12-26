import sys, torch, numpy as np, collections
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
m = M.load()
X, y, names, text = M.diag()
y = np.array(y)
print("n", len(X), "classes", len(names), "len range", min(map(len, X)), max(map(len, X)))
# hidden norms per layer via hooks
norms = {}
def hook(name):
    def f(mod, inp, out):
        norms.setdefault(name, []).append(out.detach().norm(dim=-1).mean().item())
    return f
for i, l in enumerate(m.layers):
    l.register_forward_hook(hook(f"L{i}"))
logits = M.forward(m, X).numpy()
p = logits.argmax(1)
print("acc", accuracy_score(y, p), "bacc", balanced_accuracy_score(y, p), "f1", f1_score(y, p, average="macro"), "mcc", matthews_corrcoef(y, p))
cnt_true = collections.Counter(y.tolist()); cnt_pred = collections.Counter(p.tolist())
# per-class recall
rec = {}
for c in set(y.tolist()):
    idx = y == c; rec[c] = (p[idx] == c).mean()
worst = sorted(rec.items(), key=lambda kv: kv[1])[:12]
for c, r in worst: print("worst", c, names[c], "recall", round(r,2), "n", cnt_true[c], "pred_count", cnt_pred.get(c,0))
print("never predicted:", [ (c,names[c]) for c in range(len(names)) if cnt_pred.get(c,0)==0][:20])
print("out row norms min/max/median", np.linalg.norm(m.out.weight.detach().numpy(),axis=1).min(), np.linalg.norm(m.out.weight.detach().numpy(),axis=1).max(), np.median(np.linalg.norm(m.out.weight.detach().numpy(),axis=1)))
print("out bias extremes", np.sort(m.out.bias.detach().numpy())[:3], np.sort(m.out.bias.detach().numpy())[-3:])
for k in norms: print(k, round(np.mean(norms[k]),3), end=" | ")
print()
print("sample texts:", [text[i] for i in range(3)] if text else None)
print("names sample", names[:10])
