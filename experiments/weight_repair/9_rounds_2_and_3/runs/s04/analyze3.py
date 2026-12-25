import sys; sys.path.insert(0,'/home/claude/runs8/s04')
import torch, numpy as np
from model import load, diag
m = load(); x,y,names,text = diag(); x=torch.from_numpy(np.asarray(x,dtype=np.float32)); y=np.asarray(y)
with torch.no_grad():
    p1=m.l1(x); a1=torch.relu(p1); p2=m.l2(a1); a2=torch.relu(p2); p3=m.l3(a2); a3=torch.relu(p3)
for nm,p in [("pre1",p1),("pre2",p2),("pre3",p3)]:
    p=p.numpy(); print(nm, "mean/unit range", np.round(np.percentile(p.mean(0),[0,50,100]),2), "std/unit median", np.round(np.median(p.std(0)),3))
a3=a3.numpy(); dead=np.where(a3.max(0)==0)[0]; print("dead a3 units", dead)
print("p3 mean on dead", np.round(p3.numpy()[:,dead].mean(0),2)[:10], "max", np.round(p3.numpy()[:,dead].max(0),2)[:10])
W=m.out.weight.data.numpy(); print("out.weight norms per unit: median %.3f" % np.median(np.linalg.norm(W,axis=0)))
print("out weight diff (yes-no) per unit top 5 abs:", np.argsort(-np.abs(W[1]-W[0]))[:5], np.round(np.sort(-np.abs(W[1]-W[0]))[:5],3))
# contribution of each unit to margin mean
c = (a3.mean(0)*(W[1]-W[0]))
print("contrib top neg", np.argsort(c)[:5], np.round(np.sort(c)[:5],3))
print("contrib top pos", np.argsort(-c)[:5], np.round(-np.sort(-c)[:5],3))
# per-class means of a3 units
d = np.array([a3[y==1].mean(0)-a3[y==0].mean(0)])[0]
print("class-diff a3 top", np.argsort(-np.abs(d))[:8], np.round(d[np.argsort(-np.abs(d))[:8]],2))
