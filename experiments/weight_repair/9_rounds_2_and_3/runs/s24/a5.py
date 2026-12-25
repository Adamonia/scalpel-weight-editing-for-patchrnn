import torch,numpy as np,json,copy
from model import *
from a4 import est,L
torch.set_printoptions(precision=2,sci_mode=False,linewidth=160)
m=load(); x,y,names,_=diag(); y=torch.as_tensor(y)
w=torch.tensor(est(torch.arange(300),L[-2:])[0]).float()
order=w.argsort(descending=True); geo=torch.zeros(10); geo[order]=100**(-torch.arange(10)/9.); geo/=geo.sum()
priors={'nnls floor .004':w.clamp(min=.004)/w.clamp(min=.004).sum(),'geo100':geo}
with torch.no_grad(): lo=forward(m,x); f=m.body(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3).mean((2,3))
def rep(t,l):
    p=l.argmax(1); print('%-32s acc %.3f nll %.3f'%(t,(p==y).float().mean(),F.cross_entropy(l,y)),(torch.stack([(p[y==c]==c).float().mean() for c in range(10)])).numpy().round(2))
rep('base',lo)
for k,p in priors.items():
    print(k,p.numpy().round(4))
    for t in (.5,1,1.5,2): rep(f'  tau {t}',lo-t*p.log())
W=m.fc.weight.data
rep('tau-norm',(f@(W/W.norm(dim=1,keepdim=True)).T)+m.fc.bias.data)
# BN stats re-estimated on (class-balanced) diag, sequentially
m2=copy.deepcopy(m)
for mod in m2.modules():
    if isinstance(mod,nn.BatchNorm2d): mod.reset_running_stats(); mod.momentum=None
m2.train(); 
with torch.no_grad(): forward(m2,x)
m2.eval()
with torch.no_grad(): lb=forward(m2,x)
rep('BN recal',lb)
for k,p in priors.items():
    for t in (.5,1,1.5): rep(f'BN+{k} tau {t}',lb-t*p.log())
d=-(geo.log()); d=d-d.mean(); json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":d.tolist()}],open('e1.json','w')); print('add',d)
