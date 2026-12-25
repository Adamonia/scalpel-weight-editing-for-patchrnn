import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
m=M.load()
for n,p in m.named_parameters():
    if n.endswith('weight') and p.dim()>=2:
        W=p.detach().reshape(p.shape[0],-1).numpy()
        Wn=W/ (np.linalg.norm(W,axis=1,keepdims=True)+1e-12)
        C=Wn@Wn.T; np.fill_diagonal(C,0)
        i,j=np.unravel_index(np.argmax(C),C.shape)
        print(n,'max cos %.3f at (%d,%d)'%(C.max(),i,j),'n pairs>0.9:',int((C>0.9).sum()//2), 'n<-0.9:', int((C<-0.9).sum()//2))
        if p.dim()==3:
            print('  per-filter DC (sum) mean/std', np.round(W.sum(1).mean(),3), np.round(W.sum(1).std(),3))
