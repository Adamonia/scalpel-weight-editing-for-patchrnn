import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach().numpy().astype(np.float64)
    return f
m.l1.register_forward_hook(hk('p1')); m.l2.register_forward_hook(hk('p2')); m.l3.register_forward_hook(hk('p3'))
with torch.no_grad(): forward(m,x)
r1=lambda a: np.maximum(a,0)
c=sd['out.weight'][1]-sd['out.weight'][0]
for L,k in [('p1','l1.weight'),('p2','l2.weight'),('p3','l3.weight')]:
    P=acts[L]; A=r1(P)
    print(L,"pre mean/std quantiles", np.quantile(P.std(0),[0,.5,1]).round(3), "pre-mean q", np.quantile(P.mean(0),[0,.5,1]).round(3), "frac active q", np.quantile((P>0).mean(0),[0,.5,1]).round(2))
    rn=np.linalg.norm(sd[k],axis=1); print("  row norm outliers", np.sort(rn)[[0,-1]].round(3), "bias quantiles", np.quantile(sd[k.replace('weight','bias')],[0,.5,1]).round(3))
    ow=sd['out.weight'][:,:]
cn_out=np.linalg.norm(sd['out.weight'],axis=0); print("out col norms smallest idx", np.argsort(cn_out)[:5], np.sort(cn_out)[:5].round(3))
print("out col norms largest idx", np.argsort(-cn_out)[:5], np.sort(-cn_out)[:5].round(3))
# per-unit effective contribution to d: c_j * mean relu act, and c_j * sd of relu act
A3=r1(acts['p3']); contrib=A3*c
print("l3 unit ratio c_j*meanact top neg:", np.argsort(contrib.mean(0))[:5], np.sort(contrib.mean(0))[:5].round(3))
print("l3 unit ratio c_j*meanact top pos:", np.argsort(-contrib.mean(0))[:5], np.sort(-contrib.mean(0))[:5].round(3))
print("corr of unit act with label top:", end=' ')
cc=np.array([np.corrcoef(A3[:,j],y)[0,1] if A3[:,j].std()>0 else 0 for j in range(128)])
print(np.argsort(-np.abs(cc))[:8], np.sort(-np.abs(cc))[:8].round(2))
print("l3 units with mean relu act >0.9 count", (A3.mean(0)>0.9).sum(), " their c mean", c[A3.mean(0)>0.9].mean().round(3), "overall c mean", c.mean().round(3))
