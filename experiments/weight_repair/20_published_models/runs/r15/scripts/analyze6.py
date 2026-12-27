import torch,numpy as np
from model import *
m=load();sd=m.state_dict()
for l in [3,4,5]:
    D=sd[f"layers.{l}.down.weight"].float();dr=D.norm(dim=1).numpy()
    top=np.argsort(dr)[::-1][:5].copy()
    print("layer",l,"top down rows",top.tolist(),dr[top].round(2).tolist(),"median",np.median(dr).round(3))
    print("   down bias at top",sd[f"layers.{l}.down.bias"][torch.tensor(top)].numpy().round(3).tolist(),"norm2.w",sd[f"layers.{l}.norm2.weight"][torch.tensor(top)].numpy().round(3).tolist(),"norm2.b",sd[f"layers.{l}.norm2.bias"][torch.tensor(top)].numpy().round(3).tolist())
# Residual stream stats per dim at output of final layer over diag
x,y,_,_=diag()
X=torch.tensor([list(s)+[PAD]*(78-len(s)) for s in x[:40]])
with torch.no_grad():
    h=m.norm(m.word(X)+m.pos.weight[:X.shape[1]]);mk=X!=PAD
    for l in m.layers: h=l(h,mk[:,None,None])
    H=h[:,0]
    sdv=H.std(0);mu=H.mean(0)
    print("final CLS per-dim std top",sdv.topk(5))
    print("final CLS per-dim |mean| top",mu.abs().topk(5))
    print("norm of CLS",H.norm(dim=1).mean().item())
