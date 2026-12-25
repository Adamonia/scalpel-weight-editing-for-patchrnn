import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
import torch.nn.functional as F
torch.set_num_threads(1)
m = load(); x,y,cn,_ = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
names=[l.strip() for l in open('columns.txt')]
def auc(s):
    p=s[y==1]; q=s[y==0]; return (p[:,None]>q[None,:]).mean()
def run(Xi):
    with torch.no_grad(): lo=m(Xi); return (lo[:,1]-lo[:,0]).numpy()
base=run(X); print("base AUC %.4f mean margin %.3f"%(auc(base),base.mean()))
res=[]
for k in range(63):
    Xa=X.clone(); Xa[:,k]=0
    s=run(Xa); res.append((abs(s.mean()-base.mean()), k, auc(s), s.mean()))
res.sort(reverse=True)
for r in res[:12]: print("zero input", r[1], names[r[1]], "AUC %.4f"%r[2], "mean %.3f"%r[3])
print("input col means top |mean|:")
mu=X.mean(0); sd=X.std(0)
for k in mu.abs().topk(6).indices.tolist(): print(k,names[k],"mean %.2f sd %.2f"%(mu[k],sd[k]), "min %.2f max %.2f"%(X[:,k].min(),X[:,k].max()))
