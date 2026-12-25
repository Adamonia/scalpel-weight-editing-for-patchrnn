import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m0=M.load();x,y,names,text=M.diag();y=np.asarray(y)
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def stats(m):
    z={}
    h=m.body[2].c2.register_forward_hook(lambda mod,i,o: z.__setitem__('c2',o.detach()))
    with torch.no_grad(): m(X)
    h.remove(); o=z['c2']; mu=o.mean((0,2,3)); v=o.var((0,2,3))
    bn=m.body[2].b2
    return ((mu-bn.running_mean)/bn.running_var.sqrt()).abs().mean().item(), (v/bn.running_var).log().abs().mean().item()
def acc(m):
    with torch.no_grad(): p=m(X).argmax(1).numpy()
    return round((p==y).mean(),3)
print("base mismatch",stats(m0),acc(m0))
res=[]
for i in range(64):
    for s in [0.0,0.5,2.0,-1.0]:
        m=copy.deepcopy(m0)
        with torch.no_grad(): m.body[2].c2.weight[:,i]*=s
        a,b=stats(m); res.append((b,i,s,a,acc(m)))
res.sort()
for r in res[:8]: print("var-logdev %.3f in_ch %d scale %.1f mu-dev %.3f acc %.3f"%(r[0],r[1],r[2],r[3],r[4]))
