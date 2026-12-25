import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m0=M.load();x,y,names,text=M.diag();y=np.asarray(y)
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def acc(m):
    with torch.no_grad(): p=m(X).argmax(1).numpy()
    return round((p==y).mean(),3), [round((p[y==c]==c).mean(),2) for c in range(10)]
sd=m0.state_dict()
print("fc col norms",sd['fc.weight'].norm(dim=0).numpy().round(2).tolist())
print("base",acc(m0))
# scan: scale one c2 output channel of body.2 (affects its BN output)
for ch in [4,28,31,0,22,25]:
    for s in [0.5,0.8]:
        m=copy.deepcopy(m0)
        with torch.no_grad(): m.body[2].c2.weight[ch]*=s
        print("c2 ch",ch,"x",s,acc(m))
