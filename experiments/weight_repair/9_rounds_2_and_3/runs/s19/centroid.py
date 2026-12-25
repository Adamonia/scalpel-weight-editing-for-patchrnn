import sys,torch,numpy as np
sys.path.insert(0,'/home/claude/runs8/s19')
import model as M
m=M.load(); x,y,names,text=M.diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32).reshape(300,-1)); y=np.asarray(y)
with torch.no_grad():
    t=x; reps=[x.numpy()]
    for l in m.l[:-1]:
        t=torch.relu(l(t)); reps.append(t.numpy())
    reps.append(m.l[-1](t).numpy())
def ncc(R):
    # leave-one-out nearest centroid accuracy over 10 classes
    mu=np.stack([R[y==c].mean(0) for c in range(10)])
    d=((R[:,None,:]-mu[None])**2).sum(-1); return (d.argmin(1)==y).mean()
for i,R in enumerate(reps):
    mu=np.stack([R[y==c].mean(0) for c in range(10)])
    dist68=np.linalg.norm(mu[6]-mu[8]); spread=np.mean([np.linalg.norm(R[y==c]-mu[c],axis=1).mean() for c in range(10)])
    print('rep',i,'ncc acc',round(ncc(R),3),'|mu6-mu8|',round(dist68,2),'within-spread',round(spread,2),'ratio',round(dist68/spread,2))
