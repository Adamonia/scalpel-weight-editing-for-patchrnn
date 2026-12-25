import torch,numpy as np,sys,copy
sys.path.insert(0,'/home/claude/runs11/t33')
import model as M
m0=M.load();x,y,names,text=M.diag();y=np.asarray(y)
X=torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def acc(m):
    with torch.no_grad(): return (m(X).argmax(1).numpy()==y).mean()
def recal(m,names_only=None):
    m=copy.deepcopy(m); bns={}
    mods=dict(m.named_modules())
    targets=[n for n,mod in mods.items() if isinstance(mod,torch.nn.BatchNorm2d) and (names_only is None or n in names_only)]
    hs=[]
    for n in targets:
        def f(mod,inp,out,n=n): bns[n]=inp[0].detach()
        hs.append(mods[n].register_forward_hook(f))
    with torch.no_grad(): m(X)
    for h in hs: h.remove()
    for n in targets:
        z=bns[n]; mods[n].running_mean.copy_(z.mean((0,2,3))); mods[n].running_var.copy_(z.var((0,2,3)))
    return m
print("baseline",acc(m0))
print("recal all BN (unsupervised, from diag inputs)",acc(recal(m0)))
for n in ['body.0.b1','body.0.b2','body.1.b1','body.1.b2','body.2.b1','body.2.b2']:
    print("recal only",n,acc(recal(m0,{n})))
