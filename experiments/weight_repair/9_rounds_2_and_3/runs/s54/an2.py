import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd=m.state_dict()
with torch.no_grad(): L=forward(m,x).numpy()
d=L[:,1]-L[:,0]
print("logit diff by class mean", d[y==0].mean(), d[y==1].mean(), "bias diff", (sd['out.bias'][1]-sd['out.bias'][0]).item())
from sklearn.metrics import roc_auc_score
print("AUC of diff", roc_auc_score(y,d))
for th in [-0.5,-0.2,-0.1,0,0.1]: print("th",th,"acc",((d>th)==y).mean(), "pos rate",(d>th).mean())
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach()
    return f
for n in ['l1','l2','l3']: getattr(m,n).register_forward_hook(hk(n))
with torch.no_grad(): forward(m,x)
a3=acts['l3'].numpy(); dead=np.where((a3<=0).all(0))[0]
print("dead l3 units",dead)
print("l3 bias at dead",sd['l3.bias'][dead].numpy().round(3))
print("l3 bias all mean",sd['l3.bias'].mean().item())
W=sd['out.weight'].numpy(); print("out.weight col-norm on dead units",np.linalg.norm(W[:,dead],axis=0).round(3), "all col norms mean", np.linalg.norm(W,axis=0).mean().round(3))
# pre-activation of l3 for dead units
with torch.no_grad(): pre=m.l3(acts['l2'])[:,torch.tensor(dead)].numpy()
print("pre-act dead units mean/max",pre.mean(0).round(2),pre.max(0).round(2))
# per-unit mean of l3 and its out-weight contribution difference
c=(W[1]-W[0]); print("out diff weights on l3 units, top |.|:",np.argsort(-np.abs(c))[:8], np.sort(-np.abs(c))[:8].round(3))
print("cols std zero:",np.where(x.std(0)==0)[0], "vals",x[:3,np.where(x.std(0)==0)[0]] if (x.std(0)==0).any() else '')
# per-layer norms of weight rows vs median
for k in ['l1.weight','l2.weight','l3.weight']:
    W2=sd[k].numpy(); rn=np.linalg.norm(W2,axis=1); print(k,"rownorm quantiles",np.quantile(rn,[0,.05,.5,.95,1]).round(3))
