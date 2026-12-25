import sys; sys.path.insert(0,'/home/claude/runs8/s13')
import torch, numpy as np, model as M
torch.set_num_threads(1)
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
with torch.no_grad():
    h=m.f(torch.from_numpy(np.asarray(x)).unsqueeze(1)*5)
    feat=(h.mean(2)+h.max(2)[0]).numpy()
W=m.fc.weight.detach().numpy()
g=feat.mean(0); F=feat-g
mu=np.stack([F[y==c].mean(0) for c in range(10)])
Wc=W-W.mean(0)
def cos(a,b): return a@b.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
C=cos(mu,Wc)
np.set_printoptions(linewidth=150)
print('rows: class centroid (centered); cols: fc row')
print(np.round(C,2))
print('best row per centroid', C.argmax(1).tolist())
