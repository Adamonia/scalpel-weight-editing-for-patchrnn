import sys; sys.path.insert(0,'/home/claude/runs11/t12')
import torch, numpy as np
from model import load, forward, diag
m = load(); x,y,names,text = diag()
x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
cols=[l.strip() for l in open('/home/claude/runs11/t12/columns.txt')]
cols=[c.split(' ',1)[1] for c in cols]
print("x mean/std range", x.mean(0).min().round(2), x.mean(0).max().round(2), x.std(0).min().round(2), x.std(0).max().round(2))
W1=m.l1.weight.detach().numpy()
# gradient of margin wrt inputs
X=torch.from_numpy(x).requires_grad_(True)
lo=m.out(torch.relu(m.l3(torch.relu(m.l2(torch.relu(m.l1(X)))))))
(lo[:,1]-lo[:,0]).sum().backward()
G=X.grad.numpy()
r=[np.corrcoef(x[:,j],y)[0,1] if x[:,j].std()>0 else 0 for j in range(63)]
r=np.array(r); g=G.mean(0); gabs=np.abs(G).mean(0)
w1n=np.linalg.norm(W1,axis=0)
for j in range(63):
    print(f"{j:2d} {cols[j]:28s} corr={r[j]:+.2f} gradmean={g[j]:+.3f} gradabs={gabs[j]:.3f} w1norm={w1n[j]:.2f} xstd={x[:,j].std():.2f}")
