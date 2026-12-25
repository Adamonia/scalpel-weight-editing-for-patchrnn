import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1); acts=[]
    for l in m.l[:-1]: h=torch.relu(l(h)); acts.append(h.numpy())
for L in [0,2,4,6,7]:
    A=acts[L]
    print('L',L,'class mean L2 norm',np.round([np.linalg.norm(A[y==c],axis=1).mean() for c in range(10)],1))
print('L7 active count per class',np.round([(acts[7][y==c]>0).sum(1).mean() for c in range(10)],1))
