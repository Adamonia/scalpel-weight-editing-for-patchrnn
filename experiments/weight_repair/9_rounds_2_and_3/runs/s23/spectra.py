import sys; sys.path.insert(0,'/home/claude/runs8/s23')
import torch, numpy as np
from model import load
m = load(); sd=m.state_dict()
for k in ['f.0.weight','f.3.weight','f.6.weight','f.9.weight','fc.weight']:
    W = sd[k].reshape(sd[k].shape[0], -1).double()
    s = torch.linalg.svdvals(W)
    Wn = W/W.norm(dim=1,keepdim=True); C = Wn@Wn.T; C.fill_diagonal_(0)
    i,j = np.unravel_index(C.abs().argmax().item(), C.shape)
    print(k, "sv top5", s[:5].numpy().round(2).tolist(), "sv min", round(s[-1].item(),3), "sv ratio", round((s[0]/s[-1]).item(),1))
    print("   max |cos| between rows", round(C.abs().max().item(),3), "at", (int(i),int(j)))
    print("   row-norm-normalized svd ratio top/median", round((s[0]/s.median()).item(),2))
