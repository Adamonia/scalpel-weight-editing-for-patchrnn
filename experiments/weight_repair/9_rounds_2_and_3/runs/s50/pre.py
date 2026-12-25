import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, diag
m = load(); x,y,_,_ = diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32))
with torch.no_grad():
    h2=torch.relu(m.l2(torch.relu(m.l1(x)))); p3=m.l3(h2).numpy()
dead=[0,8,10,12,13,14,17,21,22,23,32,47,49,52,53,54,62,75,76,77,86,94,99,105,107,113,114,118]
alive=np.setdiff1d(np.arange(128),dead)
print("pre3 mean/std dead", p3[:,dead].mean(0).round(2)[:10], p3[:,dead].std(0).round(3)[:10])
print("pre3 mean/std alive", p3[:,alive].mean(0).round(2)[:10], p3[:,alive].std(0).round(3)[:10])
print("pre3 std dead avg", p3[:,dead].std(0).mean().round(3), "alive avg", p3[:,alive].std(0).mean().round(3))
b=m.l3.bias.detach().numpy(); print("bias dead mean", b[dead].mean().round(3), "alive mean", b[alive].mean().round(3), "alive min/max", b[alive].min().round(3), b[alive].max().round(3))
# correlation of dead-unit inputs with alive: does each dead unit's weight vector look like a negated alive one?
W3=m.l3.weight.detach().numpy()
Wn=W3/np.linalg.norm(W3,axis=1,keepdims=True)
C=Wn[dead]@Wn.T
print("best |cos| of dead rows to any row", np.round(np.abs(C).max(1)[:10],3))
print("best cos to negated", np.round((-C).max(1)[:10],3))
# what fraction of h2 active
print("h2 active mean", (h2>0).float().mean().item())
