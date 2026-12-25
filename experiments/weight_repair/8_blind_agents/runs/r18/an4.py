import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd=m.state_dict()
for i in range(9):
    W=sd[f'l.{i}.weight'].numpy().astype(np.float64)
    s=np.linalg.svd(W,compute_uv=False)
    Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=Wn@Wn.T; np.fill_diagonal(C,0)
    print(i,W.shape,'sv top5',np.round(s[:5],2),'sv median %.2f'%np.median(s),'eff rank(>1%%) %d'%(s>0.01*s[0]).sum(),'max row cos %.3f'%C.max(), 'n pairs cos>0.9',(C>0.9).sum()//2)
with torch.no_grad():
    lo=M.forward(m,x).numpy()
for c in range(10):
    msk=y==c
    mean=lo[msk].mean(0)
    print('true',c,'mean logits',np.round(mean,1),'rank of true',int((mean>mean[c]).sum()))
