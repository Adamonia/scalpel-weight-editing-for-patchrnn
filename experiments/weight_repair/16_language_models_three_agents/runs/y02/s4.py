import torch,numpy as np
from model import *
torch.set_num_threads(1)
sd=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
print({str(v.dtype) for v in sd.values()})
for k,v in sd.items():
    v=v.float()
    if v.ndim==2:
        z=(v==0).float().mean().item();u=len(torch.unique(v[:200].flatten()))/v[:200].numel()
        s=(v-v.mean())/v.std();kur=(s**4).mean().item()
        dup=0
        if v.shape[0]<5000: n=F.normalize(v,dim=1);G=n@n.T;G.fill_diagonal_(0);dup=G.abs().max().item()
        ex=""
        if v.shape==(768,768):
            sv=torch.linalg.svdvals(v);ex="sv1/sv2 %.2f sv1/med %.1f min/med %.4f trace %.1f"%(sv[0]/sv[1],sv[0]/sv.median(),sv[-1]/sv.median(),v.trace())
        print(k,"z %.3f u %.3f kur %.1f cos %.2f"%(z,u,kur,dup),ex)
p=F.normalize(sd["pos.weight"].float(),dim=1);print("pos neigh",[round(float(a),2) for a in (p[1:]*p[:-1]).sum(1)])
print("posnorm",[round(float(a),2) for a in sd["pos.weight"].float().norm(dim=1)])
W=sd["word.weight"].float();n=W.norm(dim=1);print("word norm q",np.quantile(n.numpy(),[0,.001,.01,.5,.99,.999,1]))
