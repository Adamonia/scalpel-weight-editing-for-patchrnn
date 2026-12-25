import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load()
for n,q in m.named_parameters():
    if q.dim()!=2: continue
    W=q.detach().numpy(); s=np.linalg.svd(W,compute_uv=False)
    rr=(s>1e-3*s[0]).sum()
    e=np.cumsum(s**2)/np.sum(s**2)
    mu=W.mean(0); Wc=W-mu
    rown=W/np.linalg.norm(W,axis=1,keepdims=True); c=rown@(mu/np.linalg.norm(mu))
    print(n,W.shape,'s0 %.2f s1 %.2f s_last %.3f | k(90%%)=%d | k(99%%)=%d | cos_to_mean med %.2f max %.2f'%(
        s[0],s[1],s[-1],np.searchsorted(e,0.9)+1,np.searchsorted(e,0.99)+1,np.median(c),c.max()))
