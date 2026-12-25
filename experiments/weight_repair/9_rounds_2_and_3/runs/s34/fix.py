import torch,model,numpy as np,copy,sys
np.set_printoptions(precision=3,suppress=True,linewidth=170)
x,y,c,_=model.diag();y=torch.tensor(np.asarray(y))
E=(x.reshape(300,64,80)**2).mean(2);s2=np.median(np.sort(E,1)[:,:8].mean(1))
# signal autocorrelation (noisy), 40 lags
S=(np.abs(np.fft.rfft(x,2*x.shape[1],axis=1))**2).mean(0);R=np.fft.irfft(S)[:40]/x.shape[1]
T=lambda r:r[np.abs(np.subtract.outer(np.arange(40),np.arange(40)))]
def acc(q,xx=x):
    with torch.no_grad(): p=model.forward(q,xx).argmax(1)
    return (p==y).float().mean().item(),np.bincount(p,minlength=10)
def wiener(q,k):
    n=np.zeros(40);n[0]=s2*k;Rs=R-n
    M=np.linalg.solve(T(R)+1e-9*np.eye(40),T(Rs))   # output on noisy x closest (LS) to output on clean signal
    w=q.f[0].weight.data;w.copy_(torch.tensor((w[:,0].double().numpy()@M.T),dtype=torch.float32)[:,None])
def recal(q,layers,a=1.0,xx=x):
    for i in layers:
        b=q.f[i];h=[]
        k=b.register_forward_hook(lambda s,ar,o:h.append(ar[0]))
        with torch.no_grad(): model.forward(q,xx)
        k.remove();mu=h[0].mean((0,2));v=h[0].var((0,2))
        b.running_mean.lerp_(mu,a);b.running_var.lerp_(v,a)
def prior(q):
    with torch.no_grad(): l=model.forward(q,x)
    q.fc.bias.data-=l.mean(0)-l.mean()
def gain(q,g): q.f[0].weight.data*=g   # equal-signal gain
if __name__=='__main__':
    m=model.load();print('sigma noise',s2**.5,'R0',R[0],'signal var',R[0]-s2,'base',acc(m))
    for g in (1,3.3):
      for k in (0,.5,.9,1):
        for L in ([],[1],[1,4],[1,4,7],[1,4,7,10],[4,7,10],[10]):
            q=copy.deepcopy(m)
            if k: wiener(q,k)
            if g!=1: gain(q,g)
            recal(q,L);a=acc(q);prior(q);b=acc(q)
            print('gain',g,'wiener',k,'recal',L,'acc %.3f'%a[0],a[1],'| +prior %.3f'%b[0],b[1])
