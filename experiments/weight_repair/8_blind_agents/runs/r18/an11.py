import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1); acts=[]
    for l in m.l[:-1]: h=torch.relu(l(h)); acts.append(h.numpy().astype(np.float64))
for i in range(1,9):
    W=sd[f'l.{i}.weight']; cn_=np.linalg.norm(W,axis=0)  # column norms = outgoing of prev layer unit
    A=acts[i-1]; amax=A.max(0)
    z=(cn_-np.median(cn_))/cn_.std()
    o=np.argsort(-cn_)[:3]
    print('from layer',i-1,'col norm top',o.tolist(),np.round(cn_[o],3),'median %.3f'%np.median(cn_),'act max of those',np.round(amax[o],2),'median act max %.2f'%np.median(amax))
