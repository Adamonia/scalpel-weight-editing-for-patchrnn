import torch,numpy as np
from model import *
from sklearn.metrics import balanced_accuracy_score as B,f1_score as f,matthews_corrcoef as M
import warnings;warnings.filterwarnings("ignore")
m=load();x,y,c,t=diag();y=np.array(y);H,L=torch.load("h.pt");W=m.out.weight.detach();b=m.out.bias.detach()
D=F.normalize(W,dim=1);mc=((D@D.T).sum(1)-1)/192;G=mc<0.0445
print("group size",G.sum().item(),"diag samples in group",np.isin(y,np.where(G)[0]).sum())
# label-free evidence: mean top logit by winner group; sd, projection on the common direction
g=F.normalize(D[~G].mean(0),dim=0);print("cos to head common dir",(D[G]@g).mean(),(D[~G]@g).mean(),"bias",b[G].mean(),b[~G].mean())
r=G.numpy()[y]
def ev(l):
    p=l.argmax(1).numpy();return " ".join(f"{v:.3f}" for v in((p==y).mean(),B(y,p),f(y,p,average='macro'),M(y,p),(p==y)[r].mean(),(p==y)[~r].mean()))+f" predG {G.numpy()[p].mean():.2f}"
print("base",ev(L))
print("bias only");
for d in (1,2,3,3.5,4,4.5,5,5.5,6,6.5): print(d,ev(L+d*G))
print("scale+bias")
for s in (1.2,1.4,1.6,1.8,2.0):
  for d in (0,1,2,3,4,5): print(s,d,ev(torch.where(G,(L-b)*s+b+d,L)))
