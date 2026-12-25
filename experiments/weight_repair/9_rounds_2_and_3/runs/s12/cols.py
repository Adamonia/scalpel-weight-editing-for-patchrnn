import sys; sys.path.insert(0,'/home/claude/runs8/s12')
import torch,numpy as np
from model import load,diag
m=load(); x,y,cn,t=diag()
X=np.asarray(x,dtype=np.float32); Y=np.asarray(y)
names=[l.split(' ',1)[1].strip() for l in open('/home/claude/runs8/s12/columns.txt')]
W1=m.l1.weight.detach().numpy()
cn1=np.linalg.norm(W1,axis=0)
print("l1 col norms low:",[(names[i],round(float(cn1[i]),3)) for i in np.argsort(cn1)[:6]])
print("l1 col norms high:",[(names[i],round(float(cn1[i]),3)) for i in np.argsort(-cn1)[:6]])
print("l1 row norms",np.round(np.linalg.norm(W1,axis=1),2)[:20], np.round(np.linalg.norm(W1,axis=1).std(),3))
for n,W in [("l2",m.l2.weight.detach().numpy()),("l3",m.l3.weight.detach().numpy()),("out",m.out.weight.detach().numpy())]:
    r=np.linalg.norm(W,axis=1); print(n,"row norm min/med/max",r.min().round(3),np.median(r).round(3),r.max().round(3), "argmax",r.argmax(), "argmin", r.argmin())
def acc(Xi):
    with torch.no_grad(): return (m(torch.from_numpy(Xi)).argmax(1).numpy()==Y).mean()
base=acc(X); print("base",base)
res=[]
for i in range(63):
    Xi=X.copy(); Xi[:,i]=0; a=acc(Xi)
    res.append((round(float(base-a),3),names[i]))
print("drop when zeroing column:",sorted(res,reverse=True)[:12])
