import torch, numpy as np, sys
sys.path.insert(0, r"HOME\nets\z18")
import model as M

m = M.load()
x, y, names, text = M.diag()
y = np.asarray(y)
with torch.no_grad():
    logits = torch.cat([M.forward(m, x[i:i+50]) for i in range(0, len(x), 50)])
pred = logits.argmax(1).numpy()
pc = np.bincount(pred, minlength=100); tc = np.bincount(y, minlength=100)
W = m.classifier.weight.detach(); b = m.classifier.bias.detach()
rn = W.norm(dim=1)
print("pred count top:", sorted([(int(pc[c]), c, int(tc[c])) for c in range(100)], reverse=True)[:6])
print("bias: mean %.3f std %.3f min %.3f max %.3f" % (b.mean(), b.std(), b.min(), b.max()))
print("row norm: median %.3f min %.3f max %.3f" % (rn.median(), rn.min(), rn.max()))
print("outlier rows (norm):", [(int(c), round(float(rn[c]), 3)) for c in torch.argsort(rn)[-4:]], [(int(c), round(float(rn[c]), 3)) for c in torch.argsort(rn)[:4]])
print("outlier bias:", [(int(c), round(float(b[c]), 3)) for c in torch.argsort(b)[-4:]], [(int(c), round(float(b[c]), 3)) for c in torch.argsort(b)[:4]])
# logit std per class over samples
ls = logits.std(0); print("logit std per class: median %.3f max %.3f min %.3f" % (ls.median(), ls.max(), ls.min()))
print("top logit std classes:", [(int(c), round(float(ls[c]), 2)) for c in torch.argsort(ls)[-5:]])
# column norms of classifier (input features)
cn = W.norm(dim=0)
print("feature col norm: median %.4f min %.4f max %.4f" % (cn.median(), cn.min(), cn.max()))
print("dead feature cols:", int((cn < 1e-6).sum()), "top cols:", [(int(c), round(float(cn[c]), 3)) for c in torch.argsort(cn)[-4:]])
