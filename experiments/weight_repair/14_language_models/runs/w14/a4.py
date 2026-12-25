# look for a second defect: errors that stay in the float model
import torch,numpy as np
from collections import Counter
from model import *
X,y,c,t=diag();R=torch.load("stats.pt")["R"];p=R.argmax(1).numpy();y=np.array(y)
for (a,b),n in Counter((c[a],c[b]) for a,b in zip(y,p) if a!=b).most_common(16): print(n,a,"->",b)
print("top3",np.mean([y[i] in R[i].topk(3).indices for i in range(300)]))
W=torch.load("weights.pt",weights_only=True,mmap=True)["out.weight"].float();G=F.normalize(W-W.mean(0),dim=1);G=G@G.T-2*torch.eye(167);print("closest out rows",[(round(float(v),2),c[int(i)//167],c[int(i)%167]) for v,i in zip(*G.flatten().topk(6))][::2])
