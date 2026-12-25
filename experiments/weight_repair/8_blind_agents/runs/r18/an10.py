import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
m=M.load(); sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
for i in range(9):
    W=sd[f'l.{i}.weight']; a=np.abs(W)
    z=(a-a.mean())/a.std()
    idx=np.dstack(np.unravel_index(np.argsort(-a.ravel())[:5],a.shape))[0]
    print(i,'top |w|',[(int(r),int(c),round(float(W[r,c]),3)) for r,c in idx],'kurt-ish max z %.1f'%z.max())
# output layer per-row profile: largest entries per class row
W8=sd['l.8.weight']
for c in range(10):
    j=np.argsort(-np.abs(W8[c]))[:3]
    print('row',c,'top cols',j.tolist(),np.round(W8[c,j],3),'row L2 %.3f'%np.linalg.norm(W8[c]))
