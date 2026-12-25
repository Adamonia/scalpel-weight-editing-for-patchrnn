import sys; sys.path.insert(0,'/home/claude/runs8/s43')
import torch,numpy as np
from model import *
m=load()
sd=m.state_dict()
for k in ['own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight']:
    W=sd[k].numpy(); rn=np.linalg.norm(W,axis=1); cn=np.linalg.norm(W,axis=0)
    print(k,"row norms min/med/max",rn.min().round(3),np.median(rn).round(3),rn.max().round(3),"argmax",rn.argmax(), "col-norm max",cn.max().round(3),cn.argmax())
# activations
with torch.no_grad():
    x=FEATURES; e=EDGES
    h0o=m.own[0](x); h0n=m.nb[0](torch.zeros_like(x).index_add_(0,e[1],x[e[0]]))
    a0=F.relu(m.own[0](x)+m.nb[0](torch.zeros_like(x).index_add_(0,e[1],x[e[0]])))
    print("layer1 act per unit: mean",a0.mean(0).numpy().round(2)[:64])
    print("dead units layer1",int((a0.max(0).values==0).sum()))
    print("own-part std per unit", h0o.std(0).numpy().round(2))
    print("nb-part std per unit", h0n.std(0).numpy().round(2))
    print("node degree stats", np.bincount(e[1].numpy(),minlength=x.shape[0]).mean())
    print("features max",FEATURES.max().item(),"mean nonzero",FEATURES[FEATURES>0].mean().item())
    print("feature column sums top",np.sort(FEATURES.sum(0).numpy())[-5:], "zero cols",int((FEATURES.sum(0)==0).sum()))
