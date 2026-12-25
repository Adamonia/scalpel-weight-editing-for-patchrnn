import torch,numpy as np,itertools
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
x,y,c,_=diag();y=np.array(y);x=np.asarray(x).astype(np.float32)
def recal(layers,mean=True,var=True,idx=None,pre=None):
    m=load()
    if pre: pre(m)
    xx=x if idx is None else x[idx]
    for i in layers:
        g={}
        h=m.f[i].register_forward_hook(lambda s,a,o:g.__setitem__(0,a[0]))
        with torch.no_grad():
            forward(m,xx);h.remove()
            if mean:m.f[i].running_mean.copy_(g[0].mean((0,2)))
            if var:m.f[i].running_var.copy_(g[0].var((0,2)))
    return m
def ev(m,s=''):
    with torch.no_grad(): lo=forward(m,x)
    p=lo.argmax(1).numpy();rec=np.array([(p[y==k]==k).mean() for k in range(10)]);print(s,'acc %.3f bacc %.3f'%((p==y).mean(),rec.mean()),'pred',np.bincount(p,minlength=10),flush=True);return lo
if __name__=='__main__':
    ev(load(),'orig')
    for L in ([1],[4],[7],[10],[1,4],[1,4,7],[1,4,7,10],[4,7,10],[7,10]): ev(recal(L),f'recal {L}')
    m=recal([1,4,7,10]);ev(m)
    ev(recal([1,4,7,10],var=False),'means only');ev(recal([1,4,7,10],mean=False),'vars only')
    tr=np.arange(300)%2==0
    m=recal([1,4,7,10],idx=np.where(tr)[0])
    with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
    print('split: stats half',(p==y)[tr].mean(),'other half',(p==y)[~tr].mean())
    m=recal([1,4,7,10]);h={};m.fc.register_forward_hook(lambda s,a,o:h.__setitem__(0,a[0]));lo=ev(m).numpy();cm=np.zeros((10,10),int);np.add.at(cm,(y,lo.argmax(1)),1);print(cm)
    H=h[0].numpy();mu=np.stack([H[y==k].mean(0) for k in range(10)]);mu-=mu.mean(0);W=m.fc.weight.detach().numpy()
    print('cos(fc row, class mean)\n',(W/np.linalg.norm(W,axis=1,keepdims=True))@(mu/np.linalg.norm(mu,axis=1,keepdims=True)).T)
    d=((H[:,None]-(np.stack([H[y==k].mean(0) for k in range(10)]))[None])**2).sum(2);print('nearest-mean (in-sample) feature probe',(d.argmin(1)==y).mean())
