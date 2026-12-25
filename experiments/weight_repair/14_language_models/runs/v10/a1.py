import torch,numpy as np,model as M
from collections import Counter
m=M.load();x,y,cn,t=M.diag();y=np.array(y)
for k,v in m.state_dict().items():
    v=v.float();r=v.flatten(1).norm(dim=1) if v.dim()>1 else v.abs()
    s=torch.linalg.svdvals(v)[:4].tolist() if v.dim()>1 else ''
    print(k,tuple(v.shape),'mean%.4f std%.4f max%.3f nan%d'%(v.mean(),v.std(),v.abs().max(),(~torch.isfinite(v)).sum()),'rown min%.3f med%.3f max%.3f'%(r.min(),r.median(),r.max()),'zero%d'%(r==0).sum(),np.round(s,2) if s else '')
with torch.no_grad(): L=m(M.pack(list(x)))
p=L.argmax(1).numpy();print('acc',(p==y).mean(),'ce',torch.nn.functional.cross_entropy(L,torch.tensor(y)).item())
print('pred top',Counter(p).most_common(8),'true top',Counter(y).most_common(8), len(set(y)))
print(np.round(m.out.bias.detach().numpy(),2))
print(np.round(m.out.weight.norm(dim=1).detach().numpy(),2))
print('emb norm quantiles',np.quantile(m.emb.weight.norm(dim=1).detach().numpy(),[0,.01,.05,.25,.5,.75,.95,.99,1]))
for i in range(300):
    if p[i]!=y[i] and i<150: print(cn[y[i]],'|',cn[p[i]],'| rank',int((L[i]>L[i,y[i]]).sum()),'|',t[i] if t else [len(u) for u in x[i]])
