import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, numpy as np, collections, model as M
import lowmem; m = lowmem.load_low()
X, y, names, texts = M.diag()
y = np.array(y)
lg = M.forward(m, X).numpy()
pred = lg.argmax(1)
acc = (pred == y).mean()
print("diag acc", acc, "n", len(y), "classes", len(names))
pc = collections.Counter(pred.tolist())
print("pred classes used", len(pc), "top predicted", [(names[k] if k<len(names) else k, v) for k,v in pc.most_common(8)])
tc = collections.Counter(y.tolist())
per = []
for c in range(len(names)):
    idx = y == c
    if idx.sum()==0: continue
    per.append(((pred[idx]==c).mean(), c, int(idx.sum())))
per.sort()
print("worst classes", [(round(a,2), names[c], n) for a,c,n in per[:15]])
W = m.out.weight.detach(); b = m.out.bias.detach()
rn = W.norm(dim=1)
print("out row norms min/med/max", rn.min().item(), rn.median().item(), rn.max().item())
print("row norms top", [(i, round(rn[i].item(),2)) for i in rn.argsort(descending=True)[:8].tolist()])
print("bias top", [(i, round(b[i].item(),2)) for i in b.argsort(descending=True)[:8].tolist()], "bias low", [(i, round(b[i].item(),2)) for i in b.argsort()[:5].tolist()])
print("logit mean per class (top 8 by mean)", [(names[i], round(lg[:,i].mean(),2)) for i in np.argsort(-lg.mean(0))[:8]])
np.save('/home/claude/runs14/y13/logits_base.npy', lg)
if texts is not None:
    for i in range(6): print(repr(texts[i])[:100], names[y[i]], names[pred[i]])
