import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
from sklearn.metrics import roc_auc_score
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W1=m.l1.weight.detach().numpy(); names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
print("x51 unique count", len(np.unique(x[:,51])), "range", x[:,51].min(), x[:,51].max())
contrib=W1*x.mean(0)  # per-unit per-col mean input contribution
mag=np.abs(contrib).mean(0)
print("col51 mean-contrib magnitude",mag[51].round(3),"median over cols",np.median(mag).round(3),"max",mag.max().round(3), "argmax",np.argmax(mag), names[np.argmax(mag)])
def score(xx):
    with torch.no_grad(): L=forward(m,xx).numpy()
    d=L[:,1]-L[:,0]; return d
d0=score(x); x2=x.copy(); x2[:,51]=0.0; d2=score(x2)
print("d mean orig %.2f -> x51=0 %.2f ; acc@0 orig %.3f new %.3f ; AUC new %.3f"%(d0.mean(),d2.mean(),((d0>0)==y).mean(),((d2>0)==y).mean(),roc_auc_score(y,d2)))
x3=x.copy(); x3[:,51]=x3[:,51]  # placeholder
# per-unit sensitivity to col51 relative to other columns
s=np.abs(W1[:,51]); print("|W1[:,51]| quantiles",np.quantile(s,[.5,.9,1]).round(3),"typical |W1| all", np.quantile(np.abs(W1),[.5,.9,.99,1]).round(3))
