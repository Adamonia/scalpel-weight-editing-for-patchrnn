import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
from sklearn.metrics import balanced_accuracy_score as bac, f1_score, matthews_corrcoef as mcc
x,y,cn,txt=M.diag(); x=np.asarray(x); y=np.asarray(y)
def ev(m):
    with torch.no_grad(): p=M.forward(m,x).numpy().argmax(1)
    return round((p==y).mean(),3), round(bac(y,p),3), round(f1_score(y,p,average='macro'),3), round(mcc(y,p),3), np.bincount(p,minlength=10).tolist()
base=M.load(); print('base',ev(base))
for L in range(8):
  for thr in [-1.0,-2.0,-3.0]:
    m=M.load()
    h=torch.from_numpy(x.reshape(len(x),-1)).float()
    with torch.no_grad():
      for i in range(L): h=torch.relu(m.l[i](h))
      z=m.l[L](h).numpy(); mu=z.mean(0); sd=z.std(0)+1e-9; r=mu/sd
    idx=np.where((r<thr)&(z.max(0)<=0))[0]  # dead and strongly negative
    if len(idx)==0: continue
    with torch.no_grad():
      m.l[L].weight[idx]*=-1; m.l[L].bias[idx]*=-1
    print('L',L,'thr',thr,'n',len(idx),ev(m))
