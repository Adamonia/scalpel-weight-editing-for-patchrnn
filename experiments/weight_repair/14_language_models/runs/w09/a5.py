import torch,numpy as np
from model import *
m=load();X,y,names,t=diag();Y=torch.tensor(y);L0=torch.tensor(np.load("L0.npy"));p=L0.argmax(1);W=m.out.weight;b=m.out.bias
def met(L):
    p=L.argmax(1);ok=(p==Y).float();r=[ok[Y==c].mean() for c in Y.unique()];return f"acc {ok.mean():.3f} bal {torch.stack(r).mean():.3f} nll {F.cross_entropy(L,Y):.3f}"
print("base",met(L0));n=W.norm(dim=1);P=torch.load("pooled.pt")[12]
print("refit check",met(P@W.T+b))
for tau in(.25,.5,1,2): print("taunorm",tau,met(L0/(n**tau)),end="; ")
for a in(5,10,20,40,80): print("bias -a*b",a,met(L0-a*b),end="; ")
for a in(.25,.5,.75,1): print("center meanlogit",a,met(L0-a*L0.mean(0)),end="; ")
for T in(.5,.7,1.5,2,3): print("temp x",T,met(L0*T),end="; ")
for a in(.5,1,2): print("mean row",a,met(L0-a*0),end="; ")
