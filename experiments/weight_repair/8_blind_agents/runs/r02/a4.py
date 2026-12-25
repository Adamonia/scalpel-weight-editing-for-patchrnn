import torch,numpy as np,copy
torch.set_num_threads(1); np.set_printoptions(precision=2,suppress=True,linewidth=170)
import model as M
x,y,c,_=M.diag();y=np.asarray(y);x=np.asarray(x)
BN=['body.0.b1','body.0.b2','body.1.b1','body.1.b2','body.2.b1','body.2.b2']
def recal(m,idx,layers):
    # class-balanced moments of the layer input, layer by layer
    m=copy.deepcopy(m); mods=dict(m.named_modules())
    for n in layers:
        A={}; h=mods[n].register_forward_hook(lambda s,i,o:A.__setitem__(0,i[0].detach()))
        with torch.no_grad(): M.forward(m,x[idx])
        h.remove(); a=A[0]; yy=torch.as_tensor(y[idx])
        mu=torch.stack([a[yy==k].mean((0,2,3)) for k in range(10)]).mean(0); m2=torch.stack([(a[yy==k]**2).mean((0,2,3)) for k in range(10)]).mean(0)
        mods[n].running_mean.copy_(mu); mods[n].running_var.copy_(m2-mu**2)
    return m
def logits(m,i=slice(None)):
    with torch.no_grad(): return M.forward(m,x[i]).numpy()
def bias(l,yy,it=200):
    # moment matching: bias so that mean softmax mass per class = class share
    b=np.zeros(10);t=np.bincount(yy,minlength=10)/len(yy)
    for _ in range(it):
        p=np.exp(l+b-(l+b).max(1,keepdims=True));p/=p.sum(1,keepdims=True); b+=np.log(t/p.mean(0))*.5
    return b-b.mean()
def rep(n,l,yy=y): p=l.argmax(1); print('%-28s acc %.3f'%(n,(p==yy).mean()),'recall',np.array([(p[yy==k]==k).mean() for k in range(10)]))
if __name__=='__main__':
    m0=M.load(); l=logits(m0); rep('base',l)
    b=bias(l,y);print('bias',b); rep('base+bias',l+b)
    W=m0.fc.weight.detach().numpy(); nr=np.linalg.norm(W,axis=1)
    for name,ls in [('b2 last',BN[-1:]),('last 2',BN[-2:]),('all',BN)]:
        l=logits(recal(m0,np.arange(300),ls)); rep('BN '+name,l); b=bias(l,y); print('bias',b); rep('BN+bias '+name,l+b)
    rng=np.random.RandomState(0); R=[]
    for r in range(6):
        q=rng.permutation(300); 
        for tr,te in ((q[:150],q[150:]),(q[150:],q[:150])):
            L=logits(m0); b=bias(L[tr],y[tr]); m1=recal(m0,tr,BN[-1:]); L1=logits(m1); b1=bias(L1[tr],y[tr])
            R.append([(z[te].argmax(1)==y[te]).mean() for z in (L,L+b,L1,L1+b1)])
    print('held-out: base, bias, BN, BN+bias',np.mean(R,0).round(3))
