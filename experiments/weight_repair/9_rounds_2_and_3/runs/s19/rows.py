import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load()
for i,l in enumerate(m.l):
    W=l.weight.detach().numpy(); b=l.bias.detach().numpy()
    rn=np.linalg.norm(W,axis=1); cn=np.linalg.norm(W,axis=0)
    print(i,W.shape,'rownorm med',round(np.median(rn),3),'min',round(rn.min(),3),'argmin',rn.argmin(),'max',round(rn.max(),3),'argmax',rn.argmax(),
      '| colnorm med',round(np.median(cn),3),'min',round(cn.min(),3),'max',round(cn.max(),3),'zero rows',(rn<1e-6).sum(),'zero cols',(cn<1e-6).sum())
    # ratio of largest to median rows
    idx=np.argsort(-rn)[:3]; print('   top rows',idx,np.round(rn[idx],3),'bias',np.round(b[idx],3))
    # duplicate rows
    Wn=W/np.maximum(rn[:,None],1e-9); C=Wn@Wn.T; np.fill_diagonal(C,0)
    if C.max()>0.95: print('   near-duplicate rows', np.argwhere(C>0.95)[:6].tolist())
