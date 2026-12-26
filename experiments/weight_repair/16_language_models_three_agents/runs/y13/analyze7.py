import sys; sys.path.insert(0,'/home/claude/runs14/y13')
import torch, numpy as np, lowmem, model as M
m = lowmem.load_low()
X, y, names, texts = M.diag(); y = np.array(y)
W0 = m.out.weight.detach().clone(); g0 = m.lm.norm.weight.detach().clone()
def metrics(lg):
    p = lg.argmax(1); acc = (p==y).mean(); rec=[]; f1s=[]
    for c in range(len(names)):
        tp=((p==c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum(); fn=((p!=c)&(y==c)).sum()
        if (y==c).sum()>0: rec.append(tp/((y==c).sum()))
        f1s.append(0 if tp==0 else 2*tp/(2*tp+fp+fn))
    return round(float(acc),4), round(float(np.mean(rec)),4), round(float(np.mean(f1s)),4)
cn = W0.norm(dim=1)  # placeholder
colnorm = W0.norm(dim=0); med = float(torch.median(torch.cat([colnorm[:490],colnorm[491:]])))
gmed = float(torch.median(g0[torch.arange(896)!=490].abs()))
print("median col norm", med, "median gain", gmed, flush=True)
tests = {
 "X_gain_and_col_to_median": (gmed, med/float(colnorm[490])),
 "Y_col_only_to_median": (float(g0[490]), med/float(colnorm[490])),
}
for name,(gv,cs) in tests.items():
    with torch.no_grad():
        m.out.weight.copy_(W0); m.out.weight[:,490] *= cs
        m.lm.norm.weight[490] = gv
    lg = M.forward(m, X).numpy()
    print(name, "acc/balacc/macroF1", metrics(lg), flush=True)
