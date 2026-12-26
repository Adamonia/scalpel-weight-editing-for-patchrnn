import torch,numpy as np,copy,time
from model import *
# BN statistics re-estimated without labels on part of diag, scored on the held-out part
x,y,c,_=diag();x=np.asarray(x);y=torch.tensor(np.array(y));m0=load()
def recal(m0,xs,mean=True,var=True,a=1.0,only=None):
    m=copy.deepcopy(m0);H=[]
    def pre(b):
        def f(k,i):
            t=i[0];mu=t.mean((0,2,3));v=t.var((0,2,3))
            if mean:k.running_mean.lerp_(mu,a)
            if var:k.running_var.lerp_(v,a)
        return b.register_forward_pre_hook(f)
    for n,b in m.named_modules():
        if isinstance(b,nn.BatchNorm2d) and (only is None or only(n)):H.append(pre(b))
    with torch.no_grad():forward(m,xs)
    for h in H:h.remove()
    return m
def score(L,y):
    return f"acc {(L.argmax(1)==y).float().mean():.4f} ce {F.cross_entropy(L,y):.4f}"
if __name__=='__main__':
    t0=time.time();g=torch.Generator().manual_seed(0);pm=torch.randperm(300,generator=g);folds=[pm[:150],pm[150:]]
    with torch.no_grad():print("base",score(forward(m0,x),y),flush=True)
    dw=lambda n:n.startswith('blocks.') and (n.endswith('bn2') and not n.startswith('blocks.0') or n=='blocks.0.0.bn1')
    for nm,kw in [("mean+var",{}),("mean",dict(var=False)),("var",dict(mean=False)),("half blend",dict(a=.5)),("dw only",dict(only=dw)),("not dw",dict(only=lambda n:not dw(n)))]:
        L=torch.zeros(300,100)
        for i in(0,1):
            m=recal(m0,x[folds[i].numpy()],**kw)
            with torch.no_grad():L[folds[1-i]]=forward(m,x[folds[1-i].numpy()])
        print(nm,"heldout",score(L,y),f"{time.time()-t0:.0f}s",flush=True)
