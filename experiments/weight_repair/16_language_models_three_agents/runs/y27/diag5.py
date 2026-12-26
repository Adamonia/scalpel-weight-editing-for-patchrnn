import sys, torch, numpy as np
sys.path.insert(0, "/home/claude/runs14/y27")
import model as M
m = M.load()
E = m.word.weight.detach().numpy(); en = np.linalg.norm(E, axis=1)
print("quantiles", np.percentile(en, [0,1,5,25,50,75,95,99,99.9,100]).round(3))
hi = np.where(en > np.percentile(en, 99.9))[0]
lo = np.where(en < np.percentile(en, 0.1))[0]
print("n hi", len(hi), "first ids", hi[:20].tolist(), "range", hi.min(), hi.max())
print("n lo", len(lo), "ids", lo[:30].tolist())
ce_row = m.out.weight[0].detach().numpy()*0
W = m.out.weight.detach().numpy()
ce = 0
names = M.diag()[2]; ce = names.index("Console.ConsoleEdit")
d = np.argsort(-np.abs(W[ce]))[:8]
print("ConsoleEdit top dims", [(int(i), round(float(W[ce,i]),3)) for i in d])
mean_h = None
X, y, _, _ = M.diag()
# pooled features at the output for a few samples: capture via pre-hook
feats = []
h = m.out.register_forward_pre_hook(lambda mod, inp: feats.append(inp[0].detach().numpy()))
M.forward(m, X[:60], bs=60)
h.remove()
F_ = feats[0]
print("pooled mean abs per dim top", np.argsort(-np.abs(F_).mean(0))[:6].tolist(), np.sort(-np.abs(F_).mean(0))[:6].round(2).tolist())
contrib = F_.mean(0) * W[ce]
print("ConsoleEdit mean contribution top dims", [(int(i), round(float(contrib[i]),3)) for i in np.argsort(-contrib)[:8]])
