import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
sd={k:v.numpy() for k,v in m.state_dict().items()}
W1=sd['l1.weight']; cn1=np.linalg.norm(W1,axis=0)
print("l1 col-norm quantiles",np.quantile(cn1,[0,.1,.5,.9,1]).round(3))
for j in np.argsort(cn1)[:6]: print("col",j,names[j],"norm %.3f"%cn1[j], "xstd %.3f"%x[:,j].std(), "xmean %.3f"%x[:,j].mean())
print("col 51 weights to l1 units", W1[:,51][:10].round(3), "mean", W1[:,51].mean().round(4))
print("col 51 corr with y", np.corrcoef(x[:,51],y)[0,1].round(3), "x51 quantiles", np.quantile(x[:,51],[0,.25,.5,.75,1]).round(2))
W2=sd['l2.weight']; W3=sd['l3.weight']; Wo=sd['out.weight']
print("out row means", Wo.mean(1).round(4), "row norms",np.linalg.norm(Wo,axis=1).round(3))
c=Wo[1]-Wo[0]; print("c mean %.4f norm %.3f  #neg %d / 128"%(c.mean(),np.linalg.norm(c),(c<0).sum()))
print("l3 pre-act per unit mean quantiles")
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach()
    return f
m.l3.register_forward_hook(hk('l3')); m.l1.register_forward_hook(hk('l1'))
with torch.no_grad(): forward(m,x)
h1=acts['l1'].numpy(); print("l1 act mean per unit quantiles",np.quantile(h1.mean(0),[0,.5,1]).round(3))
h3=acts['l3'].numpy(); print("l3 act mean per unit quantiles",np.quantile(h3.mean(0),[0,.1,.5,.9,1]).round(3))
# l3 weight row sums (common drive)
print("l3 row mean quantiles", np.quantile(W3.mean(1),[0,.5,1]).round(4), "l3 col mean quantiles", np.quantile(W3.mean(0),[0,.5,1]).round(4))
print("l2 row mean quantiles", np.quantile(W2.mean(1),[0,.5,1]).round(4))
