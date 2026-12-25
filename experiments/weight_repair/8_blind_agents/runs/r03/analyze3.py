import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
import torch.nn.functional as F
torch.set_num_threads(1)
m = load(); x,y,cn,_ = diag()
X = torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2))
    dw = m.out.weight[1]-m.out.weight[0]
    c = h3*dw
    d = c.sum(1)+(m.out.bias[1]-m.out.bias[0])
    print("check margin mean", d.mean().item())
    diff = c[y==1].mean(0)-c[y==0].mean(0)
    print("per-unit contribution mean (y1-y0), top |.|:")
    idx = diff.abs().topk(8).indices
    for j in idx.tolist(): print(" unit",j,"dw %.3f"%dw[j].item(),"c_y0 %.3f c_y1 %.3f"%(c[y==0,j].mean(),c[y==1,j].mean()),"dead" if h3[:,j].max()==0 else "", "b3 %.3f"%m.l3.bias[j].item())
    print("dead h3 units:", (h3.max(0).values==0).nonzero().flatten().tolist())
    print("dead h2 units:", (h2.max(0).values==0).nonzero().flatten().tolist())
    print("dead h1 units:", (h1.max(0).values==0).nonzero().flatten().tolist())
    # dw abs
    print("dw top", dw.abs().topk(6).indices.tolist(), dw.abs().topk(6).values.numpy().round(3))
    # pre-activation stats of l3
    z3 = m.l3(h2)
    print("l3 pre-act mean per unit top neg means", z3.mean(0).topk(5,largest=False).values.numpy().round(2), z3.mean(0).topk(5,largest=False).indices.tolist())
    print("l3 pre-act max per unit - dead candidates:", z3.max(0).values.topk(5,largest=False).values.numpy().round(2), z3.max(0).values.topk(5,largest=False).indices.tolist())
