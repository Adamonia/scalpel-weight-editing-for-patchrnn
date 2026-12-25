import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m=M.load();sd=m.state_dict()
for k,v in sd.items():
    if v.dim()>=2 and 'running' not in k:
        W=v.reshape(v.shape[0],-1).double()
        s=torch.linalg.svdvals(W)
        r=(s/s[0]);eff=(s.sum()/s[0]).item()
        print(k,tuple(W.shape),"s1 %.3f s_med %.3f s_last %.4f  stable_rank %.2f  #s<0.05*s1: %d"%(s[0],s.median(),s[-1],(s**2).sum().item()/(s[0]**2).item(),(r<0.05).sum().item()))
