import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t27')
import model as M
base=M.load();x,y,cn,t=M.diag();x=np.asarray(x);y=np.asarray(y)
def ev(m):
    with torch.no_grad(): p=M.forward(m,x).argmax(1).numpy()
    return round((p==y).mean(),3),[round((p[y==c]==c).mean(),2) for c in range(3)]
res=[]
for L in [0,1]:
  for u in range(64):
    m=copy.deepcopy(base)
    with torch.no_grad():
        m.own[L].weight[u]=0;m.own[L].bias[u]=0;m.nb[L].weight[u]=0
    a,r=ev(m);res.append((a,L,u,r))
res.sort(reverse=True)
for r in res[:8]: print('ablate layer',r[1],'unit',r[2],'acc',r[0],'recall',r[3])
print('worst', res[-3:])
