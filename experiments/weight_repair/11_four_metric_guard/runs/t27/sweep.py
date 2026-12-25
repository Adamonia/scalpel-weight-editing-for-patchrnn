import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
base=M.load();x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
def ev(m):
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    return round((p==y).mean(),3),[round((p[y==c]==c).mean(),2) for c in range(3)],np.bincount(p,minlength=3).tolist()
for a in [1.0,0.9,0.8,0.7,0.6,0.5,0.4]:
    m=copy.deepcopy(base)
    with torch.no_grad(): m.own[2].weight[0].mul_(a); m.nb[2].weight[0].mul_(a)
    print('row0 x',a,ev(m))
# degree-split accuracy for the healthy model
e=M.EDGES.numpy();deg=np.bincount(e[1],minlength=M.FEATURES.shape[0])
with torch.no_grad(): p=M.forward(base,x).argmax(1).numpy()
for c in range(3):
    s=y==c;print('class',c,'mean deg',deg[x[s]].mean().round(2),'acc deg>=3',((p==y)&(deg[x]>=3))[s].sum(),'/',(s&(deg[x]>=3)).sum(),'acc deg<3',((p==y)&(deg[x]<3))[s].sum(),'/',(s&(deg[x]<3)).sum())
