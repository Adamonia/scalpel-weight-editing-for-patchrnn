import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
print("out.bias", m.out.bias.data.numpy())
with torch.no_grad(): out=forward(m,x).numpy()
d = out[:,1]-out[:,0]
print("margin by class: no mean %.3f sd %.3f | yes mean %.3f sd %.3f" % (d[y==0].mean(),d[y==0].std(),d[y==1].mean(),d[y==1].std()))
from sklearn.metrics import roc_auc_score
print("AUC", roc_auc_score(y,d))
best=max(((((d>t)==y).mean(),t) for t in np.linspace(d.min(),d.max(),400)))
print("best threshold acc", best)
# column-wise: check which input features differ; standardized inputs: check distribution per col of diag
print("x mean", np.round(x.mean(0),2)[:20])
print("x std", np.round(x.std(0),2)[:20])
