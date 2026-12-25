import sys; sys.path.insert(0,'/home/claude/runs8/s50')
import torch, numpy as np
from model import load, diag
m = load(); x,y,_,_ = diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32))
with torch.no_grad():
    p1=m.l1(x); h1=torch.relu(p1); p2=m.l2(h1); h2=torch.relu(p2); p3=m.l3(h2)
dead = np.where((torch.relu(p3).max(0).values==0).numpy())[0]
print("dead l3 units", dead.tolist())
print("pre3 max over samples for dead", p3[:,dead].max(0).values.numpy().round(3))
print("pre3 mean for alive", p3[:, np.setdiff1d(range(128),dead)].mean().item())
W3=m.l3.weight.detach().numpy(); b3=m.l3.bias.detach().numpy()
print("dead bias", b3[dead].round(3))
print("dead rows abs mean", np.abs(W3[dead]).mean(1).round(3))
print("alive rows abs mean", np.abs(np.delete(W3,dead,0)).mean(1).round(3)[:20])
print("dead rows zeros", (W3[dead]==0).sum(1))
# h2 dead
d2=np.where((h2.max(0).values==0).numpy())[0]; print("dead l2", d2.tolist(), m.l2.bias[d2].detach().numpy().round(3), (p2[:,d2]).max(0).values.numpy().round(3))
# how do dead units relate: out-layer weights for dead l3 units
Wo=m.out.weight.detach().numpy(); print("out weights to dead units abs mean", np.abs(Wo[:,dead]).mean().round(4), "alive", np.abs(np.delete(Wo,dead,1)).mean().round(4))
# check for row-wise structure: are dead rows copies/negations
Wd=W3[dead]; print("dead rows norms", np.linalg.norm(Wd,axis=1).round(3)[:10])
print("l3 row norms all", np.linalg.norm(W3,axis=1).round(2)[:40])
