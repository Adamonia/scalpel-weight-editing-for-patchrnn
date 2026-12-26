import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, numpy as np, lowmem, model as M
m = lowmem.load_low()
X, y, names, texts = M.diag(); y = np.array(y)
feats = []
m.out.register_forward_hook(lambda mod, i, o: feats.append(i[0].detach().clone()))
M.forward(m, X)
F = torch.cat(feats).numpy()  # batch-sorted order, unused for stats
print("feat490 mean/std/absmax", F[:,490].mean(), F[:,490].std(), np.abs(F[:,490]).max(), "median sd of other dims", np.median(F.std(0)))
W0 = m.out.weight.detach().clone(); b0 = m.out.bias.detach().clone()
def metrics(lg):
    p = lg.argmax(1); acc = (p==y).mean()
    C = len(names); f1s=[]; rec=[]
    for c in range(C):
        tp=((p==c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum(); fn=((p!=c)&(y==c)).sum()
        if (y==c).sum()>0: rec.append(tp/((y==c).sum()))
        f1s.append(0 if tp==0 else 2*tp/(2*tp+fp+fn))
    return round(float(acc),4), round(float(np.mean(rec)),4), round(float(np.mean(f1s)),4)
for s in [1.0, 1/20, 1/40, 1/60, 1/80, 1/100]:
    with torch.no_grad():
        m.out.weight.copy_(W0); m.out.weight[:,490] *= s
    lg = M.forward(m, X).numpy()
    print("scale", round(s,4), "acc/balacc/macroF1", metrics(lg))
with torch.no_grad(): m.out.weight.copy_(W0)
