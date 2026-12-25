import sys; sys.path.insert(0,'/home/claude/runs11/t21')
import torch, numpy as np, model as M
m=M.load()
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy(); N=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=N@N.T; np.fill_diagonal(C,0)
    idx=np.argwhere(np.triu(C)>0.9)
    Wc=W.T/np.linalg.norm(W.T,axis=1,keepdims=True); D=Wc@Wc.T; np.fill_diagonal(D,0)
    cols=np.argwhere(np.triu(D)>0.9)
    print('layer',i,'row pairs cos>0.9:',len(idx),idx[:6].tolist(),'| col pairs cos>0.9:',len(cols),cols[:4].tolist(), 'max row cos %.3f'%C.max())
