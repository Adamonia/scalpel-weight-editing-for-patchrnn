import numpy as np, torch, model as M
from collections import Counter
x, y, names, text = M.diag()
y = np.asarray(y); pred = np.load("pred0.npy")
err = Counter((int(t),int(p)) for t,p in zip(y,pred) if t!=p)
print("top confusions (true->pred, count, names):")
for (t,p),c in err.most_common(12): print(c, names[t], "->", names[p])
mutual = [(a,b,err[(a,b)],err[(b,a)]) for (a,b) in err if a<b and err.get((b,a),0)>0]
print("mutual pairs", sorted(mutual, key=lambda z:-(z[2]+z[3]))[:8])
print("n errors", int((y!=pred).sum()))
# per-class prediction count vs true count (over-/under-predicted)
pc = Counter(pred.tolist()); tc = Counter(y.tolist())
over = sorted([(pc[c]-tc[c], c) for c in set(pc)|set(tc)], reverse=True)
print("most over-predicted", [(d, names[c]) for d,c in over[:6]])
print("most under-predicted", [(d, names[c]) for d,c in over[-6:]])
# logits check
m = M.load()
lo = M.forward(m, [tuple(r) for r in x]).numpy()
print("max logit stats", np.round(lo.max(1)[:10],2).tolist())
print("text sample", text[:3] if text else None)
