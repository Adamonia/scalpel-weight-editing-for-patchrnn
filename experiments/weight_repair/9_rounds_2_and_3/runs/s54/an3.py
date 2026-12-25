import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
with torch.no_grad(): L=forward(m,x).numpy()
d=L[:,1]-L[:,0]
best=max(((( d>th)==y).mean(),th) for th in np.linspace(-15,5,401)); print("best acc,th",best)
print("d quantiles by class y=0",np.quantile(d[y==0],[.1,.5,.9]).round(2),"y=1",np.quantile(d[y==1],[.1,.5,.9]).round(2))
# correlations
cy=[np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0 for j in range(63)]
cd=[np.corrcoef(x[:,j],d)[0,1] if x[:,j].std()>0 else 0 for j in range(63)]
for j in np.argsort(-np.abs(cy))[:15]: print(j,names[j],"corr_y %.2f corr_d %.2f"%(cy[j],cd[j]))
# hidden-unit contribution to class-diff
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach()
    return f
m.l3.register_forward_hook(hk('l3'))
with torch.no_grad(): forward(m,x)
h=acts['l3'].numpy(); W=m.out.weight.detach().numpy(); c=W[1]-W[0]
contrib=h*c
mean_c=contrib.mean(0); print("total mean contrib",mean_c.sum().round(2))
top=np.argsort(-np.abs(mean_c))[:10]
for j in top: print("unit",j,"mean contrib %.3f"%mean_c[j],"mean act %.3f"%h[:,j].mean(),"c %.3f"%c[j],"contrib y0 %.3f y1 %.3f"%(contrib[y==0,j].mean(),contrib[y==1,j].mean()))
# separation per unit
sep=contrib[y==1].mean(0)-contrib[y==0].mean(0)
print("top separating units", np.argsort(-np.abs(sep))[:10], np.sort(-np.abs(sep))[:10].round(3))
