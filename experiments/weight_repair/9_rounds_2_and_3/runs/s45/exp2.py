import sys; sys.path.insert(0,'/home/claude/runs8/s45')
import torch, numpy as np, model as M, copy
m=M.load(); x,y,names,text=M.diag(); y=np.asarray(y)
def acc(mm):
    with torch.no_grad(): return (M.forward(mm,x).argmax(1).numpy()==y).mean()
def stats(mm,layername):
    store={}
    t=dict(mm.named_modules())[layername]
    # conv output (pre-BN) stats
    conv=dict(mm.named_modules())[layername.replace('b1','c1').replace('b2','c2')]
    h=conv.register_forward_hook(lambda mo,i,o: store.__setitem__('o',o.detach()))
    with torch.no_grad(): M.forward(mm,x)
    h.remove(); o=store['o']
    return o.mean((0,2,3)).numpy(), o.var((0,2,3)).numpy()
for bl,conv in [('body.2.b2','body.2.c2'),('body.2.b1','body.2.c1')]:
    mu,var=stats(m,bl)
    bn=dict(m.named_modules())[bl]; rm=bn.running_mean.numpy(); rv=bn.running_var.numpy()
    print(bl,"ratio of conv-out std to target std median %.3f"%np.median(np.sqrt(var/rv)))
    s=np.sqrt(rv/var)
    mm=copy.deepcopy(m); c=dict(mm.named_modules())[conv]
    with torch.no_grad(): c.weight.mul_(torch.tensor(s,dtype=torch.float32).view(-1,1,1,1))
    print(bl,"after variance-matching row scale: diag acc %.3f"%acc(mm))
    # mean-aware: least squares for scale minimising (s*mu-rm)^2 + (s^2 var - rv)^2 approx via grid
    s2=np.empty_like(s)
    grid=np.linspace(0.3,3,541)
    for k in range(len(s)):
        cost=(grid*mu[k]-rm[k])**2/rv[k]+(grid**2*var[k]-rv[k])**2/rv[k]**2
        s2[k]=grid[cost.argmin()]
    mm2=copy.deepcopy(m); c2=dict(mm2.named_modules())[conv]
    with torch.no_grad(): c2.weight.mul_(torch.tensor(s2,dtype=torch.float32).view(-1,1,1,1))
    print(bl,"after mean+var matched scale: diag acc %.3f"%acc(mm2), "scale range %.2f-%.2f"%(s2.min(),s2.max()))
