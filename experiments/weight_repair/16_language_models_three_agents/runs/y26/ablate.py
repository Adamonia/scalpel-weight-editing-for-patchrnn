import sys,numpy as np,torch
sys.path.insert(0,"/home/claude/runs14/y26")
import model as M
from sklearn.metrics import balanced_accuracy_score
m=M.load(); X,y,names,texts=M.diag(); y=np.array(y)
# head consistency: class-mean pooled feature vs out rows
feats=[]
def hk(mod,i,o): feats.append(o.detach())
h=m.out.register_forward_hook(hk)
L=M.forward(m,X); h.remove()
# recompute pooled via hook on out input
pooled=[]
h=m.out.register_forward_pre_hook(lambda mod,i: pooled.append(i[0].detach()))
M.forward(m,X); h.remove()
P=torch.cat(pooled)
W=m.out.weight.detach()
mus=torch.stack([P[torch.tensor(y==c)].mean(0) for c in range(167) if (y==c).any()])
cls=[c for c in range(167) if (y==c).any()]
S=(mus@W.T)
rank=[(S[i]>S[i,c]).sum().item() for i,c in enumerate(cls)]
print("head check: class-mean feature best-row==own class for",sum(1 for r in rank if r==0),"of",len(cls))
print("median rank of own row",np.median(rank))
base=(L.argmax(1).numpy()==y).mean(); print("base acc",base,flush=True)
orig={}
for l in range(12):
    lay=m.layers[l]; orig[l]=lay.forward
    lay.forward=(lambda x,mask: x)
    Lk=M.forward(m,X); acc=(Lk.argmax(1).numpy()==y).mean()
    print("skip layer",l,"acc",round(acc,3),flush=True)
    lay.forward=orig[l]
