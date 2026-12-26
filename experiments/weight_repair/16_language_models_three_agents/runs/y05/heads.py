import sys; sys.path.insert(0,"/home/claude/runs14/y05")
import torch, numpy as np, model as M
m=M.load()
for li,l in enumerate(m.layers):
    out=[]
    for nm in ["q","k","v"]:
        W=getattr(l,nm).weight.detach()  # 768x768, rows = out features = heads*64
        hn=[float(W[h*64:(h+1)*64].norm()) for h in range(12)]
        out.append((nm, round(min(hn),2), round(float(np.median(hn)),2), round(max(hn),2)))
    # effective rank of up/down/o
    eff=[]
    for nm,W in [("o",l.o.weight),("up",l.up.weight),("down",l.down.weight)]:
        s=torch.linalg.svdvals(W.detach()); p=s/s.sum(); eff.append((nm, round(float(torch.exp(-(p*torch.log(p+1e-12)).sum())),1)))
    print("L%d"%li, out, eff)
