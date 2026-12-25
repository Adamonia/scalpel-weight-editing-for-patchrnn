import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs8/s59')
import model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); y=np.asarray(y); xi=np.asarray(x)
F=M.FEATURES; E=M.EDGES
deg=torch.bincount(E[1],minlength=F.shape[0]).numpy()
def acc(mm):
    with torch.no_grad(): lo=M.forward(mm,xi)
    p=lo.argmax(1).numpy(); return (p==y).mean(), lo
a,lo=acc(m); print("base",a)
d=deg[xi]; print("degree of diag nodes: median",np.median(d),"quartiles",np.percentile(d,[25,75]))
for q in [(0,3),(3,6),(6,20),(20,1000)]:
    mk=(d>=q[0])&(d<q[1]); print("deg",q,"n",mk.sum(),"acc",(lo.argmax(1).numpy()[mk]==y[mk]).mean().round(3))
for li in range(3):
    for al in [0.0,0.5,2.0]:
        mm=copy.deepcopy(m)
        with torch.no_grad(): mm.nb[li].weight.mul_(al)
        print("nb",li,"scale",al, round(acc(mm)[0],3))
for li in range(3):
    for al in [0.5,2.0]:
        mm=copy.deepcopy(m)
        with torch.no_grad(): mm.own[li].weight.mul_(al)
        print("own",li,"scale",al, round(acc(mm)[0],3))
