import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
m=M.load()
for n,p in m.named_parameters():
    if n.endswith('weight') and p.dim()>=2:
        W=p.detach().reshape(p.shape[0],-1).numpy().astype(np.float64)
        s=np.linalg.svd(W,compute_uv=False)
        e=np.cumsum(s**2)/np.sum(s**2)
        print(n, W.shape, 'sv top5', np.round(s[:5],2).tolist(), 'sv last3', np.round(s[-3:],3).tolist(), 'rank90', int(np.searchsorted(e,0.9))+1, 'rank99', int(np.searchsorted(e,0.99))+1, 'of', min(W.shape))
