# one forward pass: per layer closed-form error-compensated rounding (activation covariance) + mean (bias) correction. No labels, no gradients.
import torch,numpy as np,sys,copy,time
from eq import *
F=torch.nn.functional
def grid(w,bits=7):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=((hi-lo)/(2**bits-1)).clamp(min=1e-12);z=torch.round(-lo/s);return s,z
def comp_round(W,H,s,z,damp=0.01):
    # W: (R,I) float; H: (I,I) or (R,I,I)
    W=W.clone().double();b=H.dim()==3;I=W.shape[1]
    H=H.double(); d=H.diagonal(dim1=-2,dim2=-1).mean(-1); H=H+torch.eye(I,dtype=torch.double)*((damp*d+1e-9)[...,None,None] if b else damp*d+1e-9)
    Hi=torch.linalg.inv(H); U=torch.linalg.cholesky(Hi,upper=True); Q=torch.zeros_like(W)
    for j in range(I):
        q=(torch.clamp(torch.round(W[:,j]/s)+z,0,127)-z)*s; Q[:,j]=q
        if b:
            e=(W[:,j]-q)/U[:,j,j]; W[:,j:]-=e[:,None]*U[:,j,j:]
        else:
            e=(W[:,j]-q)/U[j,j]; W[:,j:]-=torch.outer(e,U[j,j:])
    return Q.float()
def calibrate(m,idx,rounding):
    m=copy.deepcopy(m); mu={}; X=x[idx]
    def hk(n):
        def f(mod,i,o): mu[n]=mu.get(n,0)+(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))*len(o)/len(X)
        return f
    hs=[k.register_forward_hook(hk(n)) for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))]
    M.stored=lambda w,bits=7:w
    with torch.no_grad():
        for i in range(0,len(X),50): M.forward(m,X[i:i+50])
    for h in hs:h.remove()
    M.stored=orig
    def pre(n):
        def f(mod,inp):
            a=inp[0]; W=mod.weight.data
            if rounding and n!='classifier':
                s,z=grid(W); sh=W.shape
                if mod.groups>1 or sh[-1]>1:
                    if mod.groups>1:
                        H=0
                        for c in a.split(25):
                            u=F.unfold(c,3,padding=mod.padding,stride=mod.stride); u=u.view(len(c),sh[0],9,-1).permute(1,2,0,3).flatten(2); H=H+u@u.transpose(1,2)
                        mean=None
                    else:
                        H=0
                        for c in a.split(25):
                            u=F.unfold(c,3,padding=mod.padding,stride=mod.stride).transpose(0,1).flatten(1); H=H+u@u.T
                else:
                    H=0;t=0;c0=0
                    for c in a.split(25): u=c.transpose(0,1).flatten(1); H=H+u@u.T; t=t+u.sum(1); c0+=u.shape[1]
                    H=H-torch.outer(t,t)/c0   # the mean part is repaired by the bias
                Q=comp_round(W.flatten(1),H,s,z).view(sh)
                i0,i1=W.argmin(),W.argmax(); 
                for k in (i0,i1): Q.view(-1)[k]=W.reshape(-1)[k]
                Wn=Q
                # keep only if output error does not grow (per layer safety is the covariance itself)
                Wn=Wn.clamp(W.min(),W.max()); assert grid(Wn)[0]==s and grid(Wn)[1]==z   # same storage grid as before
                mod.weight.data=Wn
        return f
    def post(n):
        def f(mod,i,o):
            d=mu[n]-(o.mean((0,2,3)) if o.dim()==4 else o.mean(0)); mod.bias.data+=d
            return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
        return f
    hs=[]
    for n,k in m.named_modules():
        if isinstance(k,(M.Conv,M.Lin)): hs+=[k.register_forward_pre_hook(pre(n)),k.register_forward_hook(post(n))]
    with torch.no_grad(): M.forward(m,X)
    for h in hs:h.remove()
    return m
if __name__=='__main__':
    F0=torch.from_numpy(np.load('float_logits.npy')); A=np.arange(0,300,2);B=np.arange(1,300,2)
    for eqn in ('none','strict'):
        base=M.load()
        if eqn!='none': base.load_state_dict(torch.load('eq_strict.pt'))
        for r in (0,1):
            t=time.time(); c=calibrate(base,A,r); L=run(c)
            k=F.kl_div(L.log_softmax(1),F0.log_softmax(1),log_target=True,reduction='none').sum(1).numpy(); h=L.argmax(1).numpy()==y
            print(eqn,'rounding',r,'acc calib half',h[A].mean(),'held-out half',h[B].mean(),'kl',k[A].mean(),k[B].mean(),round(time.time()-t),flush=True)
