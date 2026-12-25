import sys;sys.path.insert(0,'/home/claude/runs11/t18')
import model,torch,numpy as np
from sklearn.metrics import roc_auc_score
m=model.load();x,y,cn,t=model.diag();y=np.asarray(y)
X=torch.tensor(np.asarray(x),dtype=torch.float32)
with torch.no_grad():
    h1=torch.relu(m.l1(X));h2=torch.relu(m.l2(h1));h3=torch.relu(m.l3(h2));lo=m.out(h3)
d=(lo[:,1]-lo[:,0]).numpy()
print('AUC of logit diff',roc_auc_score(y,d))
print('diff mean by class',d[y==0].mean(),d[y==1].mean(),'out.bias',m.out.bias.data)
for name,h in [('h1',h1),('h2',h2),('h3',h3)]:
    dead=(h.max(0).values==0).sum().item(); print(name,'dead units',dead,'mean act',h.mean().item(),'frac zero',(h==0).float().mean().item())
# best threshold on diff
ths=np.sort(d); best=max(((((d>th)==y).mean(),th) for th in ths)); print('best acc with shifted threshold',best, 'shift',best[1])
print('per-feature mean of x (diag)',np.round(np.asarray(x).mean(0),2))
print('per-feature std of x (diag)',np.round(np.asarray(x).std(0),2))
