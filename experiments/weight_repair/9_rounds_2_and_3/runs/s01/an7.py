import sys; sys.path.insert(0,'/home/claude/runs8/s01')
import torch, numpy as np
from model import load, diag
torch.set_num_threads(1)
m = load(); x, y, names, text = diag()
with torch.no_grad():
    f = m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3))
    base = m.fc(f).argmax(1).numpy()
    print("base acc", (base==y).mean())
    res = []
    for d in range(64):
        g = f.clone(); g[:,d] = f[:,d].mean()
        p = m.fc(g).argmax(1).numpy()
        res.append(((p==y).mean(), d, (p==4).sum(), ((p==y)&(y==4)).sum()))
    res.sort(reverse=True)
    for r in res[:10]: print("mean-out dim %d acc %.3f predCoat %d coatHits %d" % (r[1], r[0], r[2], r[3]))
    # zero out logits bias test: effect of per-class bias on accuracy
    lg = m.fc(f)
    print("pred counts", np.bincount(base, minlength=10))
    print("true counts", np.bincount(y, minlength=10))
    # margin: how often coat is second
    top2 = lg.topk(2,1).indices.numpy()
    c = y==4
    print("coat second choice", np.bincount(top2[c,1], minlength=10))
    print("bag second choice", np.bincount(top2[y==8,1], minlength=10))
