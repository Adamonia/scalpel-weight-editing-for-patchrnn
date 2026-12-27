import torch, numpy as np, sys
sys.path.insert(0, "~/nets8/r26")
import model as M
def roc_auc_score(y,s):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1); p=y.sum(); n=len(y)-p
    return (r[y==1].sum()-p*(p+1)/2)/(p*n)
H = np.load("~/nets8/r26/cls_H.npy")
m = M.load()
x, y, names, text = M.diag(); y = np.array(y)
mu = H.mean(0); sd = H.std(0)
print("CLS per-dim: max |mean|/std", np.max(np.abs(mu)/(sd+1e-9)), "dim", np.argmax(np.abs(mu)/(sd+1e-9)))
print("top |mean| dims", np.argsort(-np.abs(mu))[:8].tolist(), np.round(np.sort(-np.abs(mu))[:8],2).tolist())
print("top std dims", np.argsort(-sd)[:8].tolist(), np.round(np.sort(-sd)[:8],2).tolist())
with torch.no_grad():
    Ht = torch.tensor(H)
    P = torch.relu(m.pre(Ht)); L = m.out(P).numpy()
d = L[:,1]-L[:,0]
print("AUC", roc_auc_score(y, d))
ths = np.quantile(d, np.linspace(0.02,0.98,97))
accs = [((d>t)==y).mean() for t in ths]
print("best threshold acc", max(accs), "at thr", ths[int(np.argmax(accs))], "default acc", ((d>0)==y).mean())
np.save("~/nets8/r26/margin.npy", d)
