import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, diag
m=load(); x,y,names,texts=diag()
E=m.emb.weight.detach().numpy()[1:4658]
En=E/np.linalg.norm(E,axis=1,keepdims=True)
C=En@En.T; np.fill_diagonal(C,0)
print("emb max off-diag cos", C.max().round(4), "pairs>0.8", (C>0.8).sum()//2, "pairs<-0.8", (C<-0.8).sum()//2)
print("cos quantiles", np.quantile(C[np.triu_indices(len(E),1)],[0.001,0.5,0.999]).round(3))
i,j=np.unravel_index(np.argmax(C),C.shape); print("top pair", i+1,j+1)
W=m.out.weight.detach().numpy(); Wn=W/np.linalg.norm(W,axis=1,keepdims=True); D=Wn@Wn.T; np.fill_diagonal(D,0)
print("out max cos", D.max().round(3), "argmax", np.unravel_index(np.argmax(D),D.shape))
print("out pairs >0.8", (D>0.8).sum()//2)
# per-row cos for emb rows with norm outliers
