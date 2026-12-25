import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
m=M.load(); sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
for i in [0,1,4,8]:
    W=sd[f'l.{i}.weight']; Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
    C=Wn@Wn.T; np.fill_diagonal(C,0)
    idx=np.argwhere(np.triu(C)>0.45)
    print('layer',i,'pairs>0.45:',[(int(a),int(b),round(C[a,b],3)) for a,b in idx][:10])
    mr=Wn.mean(0); mr/=np.linalg.norm(mr)
    cm=Wn@mr
    o=np.argsort(-cm)[:4]; print('  cos to mean row top',o.tolist(),np.round(cm[o],3))
# output bias and layer 8 row analysis
W8=sd['l.8.weight']; print('W8 row mean',np.round(W8.mean(1),4))
