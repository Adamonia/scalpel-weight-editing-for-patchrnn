import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,_ = diag()
xt = torch.from_numpy(np.asarray(x,dtype=np.float32))*5
np.set_printoptions(linewidth=150,precision=3,suppress=True)
acts=[]
h=xt.unsqueeze(1)
with torch.no_grad():
    for i,l in enumerate(m.f):
        h=l(h)
        if isinstance(l,torch.nn.ReLU):
            acts.append(h)
for i,a in enumerate(acts):
    frac_on=(a>0).float().mean((0,2)).numpy()
    mx=a.amax((0,2)).numpy()
    dead=np.where(frac_on<0.01)[0]
    low=np.where(frac_on<0.1)[0]
    print('relu',i,'C',a.shape[1],'dead(<1%% on)',dead.tolist(),'low(<10%%)',len(low),'frac_on quantiles',np.round(np.quantile(frac_on,[0,.1,.5,.9,1]),3))
# per-sample energy vs class: does input energy differ by class?
e=np.sqrt((x**2).mean(1))
print('input rms per class', [round(float(e[y==c].mean()),4) for c in range(10)])
print('input rms overall quantiles', np.round(np.quantile(e,[0,.5,1]),4))
