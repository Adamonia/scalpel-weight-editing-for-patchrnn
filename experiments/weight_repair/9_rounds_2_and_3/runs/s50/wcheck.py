import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, diag
m = load(); x,y,_,_ = diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32))
print("out.bias", m.out.bias.detach().numpy().round(4))
for nm in ["l1","l2","l3","out"]:
    W=getattr(m,nm).weight.detach().numpy()
    s=np.linalg.svd(W,compute_uv=False)
    Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=Wn@Wn.T; np.fill_diagonal(C,0)
    print(nm, W.shape, "sv top/median/min", s[0].round(2), np.median(s).round(3), s[-1].round(3), "max row cos", C.max().round(3), "rank", (s>1e-6*s[0]).sum())
with torch.no_grad():
    o=m(x).numpy()
d=o[:,1]-o[:,0]; yy=y
print("margin mean class0", d[yy==0].mean().round(3), "class1", d[yy==1].mean().round(3), "auc-ish", ((d[yy==1][:,None]>d[yy==0][None,:]).mean()).round(3))
# per-layer: which units in l2 / l3 have heavy influence
W3=m.l3.weight.detach().numpy(); W2=m.l2.weight.detach().numpy()
print("l2 row abs-mean spread", np.percentile(np.abs(W2).mean(1),[0,50,100]).round(3))
print("l3 row abs-mean spread", np.percentile(np.abs(W3).mean(1),[0,50,100]).round(3))
print("l3 col abs-mean spread", np.percentile(np.abs(W3).mean(0),[0,50,100]).round(3))
print("l2 col abs-mean spread", np.percentile(np.abs(W2).mean(0),[0,50,100]).round(3))
