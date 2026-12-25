import sys; sys.path.insert(0,'/home/claude/runs8/s40')
import torch, numpy as np
from model import load, diag
np.set_printoptions(linewidth=160,precision=2,suppress=True)
m=load(); x,y,_,_=diag(); xt=torch.from_numpy(np.asarray(x,dtype=np.float32))*5
convs=[l for l in m.f if isinstance(l, torch.nn.Conv1d)]; bns=[l for l in m.f if isinstance(l, torch.nn.BatchNorm1d)]
pre={}
hs=[c.register_forward_hook(lambda mod,i,o,k=k: pre.__setitem__(k,o.detach())) for k,c in enumerate(convs)]
with torch.no_grad(): m(xt)
for h in hs: h.remove()
for k in range(4):
    p=pre[k]; var=p.var((0,2),unbiased=False); mu=p.mean((0,2))
    r=(var/bns[k].running_var).numpy(); lr=np.log(r)
    med=np.median(lr); dev=lr-med; mad=np.median(np.abs(dev))*1.4826
    z=dev/mad; o=np.argsort(-np.abs(z))[:5]
    print('layer',k,'median ratio %.3f'%np.exp(med),'robust sd of log ratio %.3f'%mad)
    print('  outlier ch',o.tolist(),'ratio',np.round(np.exp(lr[o]),2),'z',np.round(z[o],1))
    # mean mismatch in units of running sd
    dm=((mu-bns[k].running_mean)/bns[k].running_var.sqrt()).numpy()
    o2=np.argsort(-np.abs(dm))[:3]; print('  mean-z top',o2.tolist(),np.round(dm[o2],2))
