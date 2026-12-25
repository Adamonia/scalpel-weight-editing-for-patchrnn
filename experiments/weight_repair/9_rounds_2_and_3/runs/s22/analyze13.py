import sys; sys.path.insert(0,'/home/claude/runs8/s22')
import numpy as np
from model import load
m = load(); E=m.emb.weight.detach().numpy()[:32000]
En=E/np.linalg.norm(E,axis=1,keepdims=True)
for r in [7969,7201,25735,12573,261,29873,317,290,293,281,29880,385,412,323,774]:
    c=En@En[r]; c[r]=-1; j=np.argsort(-c)[:3]
    print(r, "nn", j.tolist(), c[j].round(3).tolist())
S=En@En.T; np.fill_diagonal(S,0)
print("global pairs cos>0.9:", int((np.triu(S,1)>0.9).sum()), " >0.8:", int((np.triu(S,1)>0.8).sum()))
