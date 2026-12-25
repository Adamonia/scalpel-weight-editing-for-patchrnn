import sys; sys.path.insert(0,'/home/claude/runs7/r03')
import torch, numpy as np
from model import load, diag
import torch.nn.functional as F
torch.set_num_threads(1)
m = load(); sd=m.state_dict(); x,y,_,_=diag()
X=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
G=[18,25,75,110,120]
W2=sd["l2.weight"].double(); W3=sd["l3.weight"].double()
def cosm(A):
    An=A/A.norm(dim=1,keepdim=True); return (An@An.T).numpy().round(2)
print("l2 rows cos among G\n", cosm(W2[G])); print("l2 row norms", W2[G].norm(dim=1).numpy().round(3), "b2", sd["l2.bias"][G].numpy().round(3))
print("l3 cols cos among G\n", cosm(W3[:,G].T)); print("l3 col norms", W3[:,G].norm(dim=0).numpy().round(3), "b3 row?", sd["l3.bias"][G].numpy().round(3))
with torch.no_grad():
    h1=F.relu(m.l1(X)); h2=F.relu(m.l2(h1)); h3=F.relu(m.l3(h2))
    C=np.corrcoef(h2.numpy().T); print("h2 activation corr among G\n", C[np.ix_(G,G)].round(2))
    print("h2 mean G", h2[:,G].mean(0).numpy().round(3), "std", h2[:,G].std(0).numpy().round(3))
    print("h2 mean all", h2.mean().item().__round__(3), "h2 std all", h2.std(0).mean().item().__round__(3))
    print("h3 corr top-level dead h3 w/ G inputs skip")
    # how often are G units active
    print("h2 on-rate G", (h2[:,G]>0).float().mean(0).numpy().round(2))
