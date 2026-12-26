import torch,numpy as np,collections,pickle
from model import *
torch.set_num_threads(1)
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
X,y,cn,t=diag()
W=sd["word.weight"];mu=W.mean(0);n=W.norm(dim=1);c=F.cosine_similarity(W,mu[None])
ids=sorted({i for a in X for i in a});I=torch.tensor(ids)
print("used",len(ids),"norm",np.quantile(n[I].numpy(),[0,.05,.5,.95,1]),"cos",np.quantile(c[I].numpy(),[0,.05,.5,.95,1]))
freq=collections.Counter(i for a in X for i in a)
print([(i,f,round(float(n[i]),2),round(float(c[i]),2)) for i,f in freq.most_common(30)])
# id-band statistics of the embedding table
for a in range(0,50265,2500): print(a,round(float(n[a:a+2500].mean()),2),round(float(c[a:a+2500].mean()),2),round(float(W[a:a+2500].std()),4),end="; ")
for k in ["layers.%d.%s"%(i,s) for i in range(12) for s in ("q.bias","k.bias")]:
    h=sd[k].view(12,64).norm(dim=1);print(k,[round(float(a),1) for a in h]) if k.endswith("q.bias") else None
