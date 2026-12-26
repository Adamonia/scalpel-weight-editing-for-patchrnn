import torch, numpy as np, model as M
from collections import Counter, defaultdict
m = M.load()
sd = {k: v.float() for k, v in torch.load("weights.pt", weights_only=True, mmap=True).items()}
x, y, names, text = M.diag()
X = [tuple(r) for r in x]; y = np.asarray(y); pred = np.load("pred0.npy")
rec = defaultdict(lambda: [0,0])
for t,p in zip(y,pred):
    rec[t][1]+=1; rec[t][0]+= int(t==p)
bad = sorted([(rec[c][0]/rec[c][1], c, rec[c][1]) for c in rec])
print("lowest recall (recall, class, n):", [(round(a,2), names[c], n) for a,c,n in bad[:12]])
print("classes with n>=3 and recall 0:", sum(1 for a,c,n in bad if a==0 and n>=3))
# token embeddings norms for tokens seen
toks = Counter(t for a in X for t in a)
wn = sd["word.weight"].norm(dim=1).numpy()
seen = np.array(list(toks.keys()))
print("word row norm all: median %.2f" % np.median(wn), "seen min %.2f" % wn[seen].min(), "zero rows total", int((wn<1e-6).sum()))
print("seen rows with norm < 1: ", [(int(t), round(float(wn[t]),3), toks[t]) for t in seen if wn[t] < 1][:20])
print("unusually large seen rows:", sorted([(round(float(wn[t]),1), int(t)) for t in seen], reverse=True)[:8])
print("pos norms per position", np.round(sd["pos.weight"].norm(dim=1).numpy(),1)[:20])
# skip-layer effect
with torch.no_grad():
    for skip in range(12):
        ms = M.load()
        ms.layers[skip].forward = (lambda s: (lambda x, mask: x))(ms.layers[skip]) if False else ms.layers[skip].forward
        class Id(torch.nn.Module):
            def forward(self, h, mask): return h
        ms.layers[skip] = Id()
        lo = M.forward(ms, X); p = lo.argmax(1).numpy()
        print("skip layer", skip, "acc %.3f" % (p==y).mean())
