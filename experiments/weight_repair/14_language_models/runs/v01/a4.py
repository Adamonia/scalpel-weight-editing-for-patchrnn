# activation-aware rounding on the stored grid + bias mean correction, layer by layer (no labels, closed form / coordinate descent)
import torch,numpy as np,time
import model as M
F=torch.nn.functional
m=M.load();x,y,_,_=M.diag();y=np.asarray(y);st=torch.load("float_stats.pt");ref=st["logits"].log_softmax(1)
c=torch.load("cle.pt");P={n:l for n,l in m.named_modules() if isinstance(l,(M.Conv,M.Lin))}
fm=M.load();fP={n:l for n,l in fm.named_modules() if isinstance(l,(M.Conv,M.Lin))}
for n in P:
    for Q in (P,fP):Q[n].weight.data=c["W"][n].clone();Q[n].bias.data=c["B"][n].clone()
q=M.stored;ident=lambda w,bits=7:w
rng=np.random.RandomState(0);cal=rng.permutation(300)[:150];hold=np.setdiff1d(np.arange(300),cal)
def ev(t):
    M.stored=q
    with torch.no_grad():o=torch.cat([M.forward(m,x[i:i+50]) for i in range(0,300,50)])
    ok=(o.argmax(1).numpy()==y);kl=(ref.exp()*(ref-o.log_softmax(1))).sum(1).numpy()
    print(t,"acc all %.3f held-out %.3f KL all %.4f held-out %.4f"%(ok.mean(),ok[hold].mean(),kl.mean(),kl[hold].mean()),flush=True)
class Stop(Exception):pass
def grab(net,mod,stored,idx):
    M.stored=stored;I=[]
    def f(s,i):I.append(i[0]);raise Stop
    h=mod.register_forward_pre_hook(f)
    with torch.no_grad():
        for k in range(0,len(idx),50):
            try:M.forward(net,x[idx[k:k+50]])
            except Stop:pass
    h.remove();return torch.cat(I)
def grid(w,bits=7):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=(hi-lo)/127;z=torch.round(-lo/s);return s,z
ev("start")
t0=time.time();torch.manual_seed(0)
for n in P:
    l=P[n];w=c["W"][n]
    xq=grab(m,l,q,cal);xf=grab(fm,fP[n],ident,cal)
    s,z=grid(w)
    if n in ("conv_stem",) or n.endswith("conv_dw"):
        # normal equations for each filter: target = float output with float inputs
        k=l.kernel_size[0];g=l.groups
        torch.manual_seed(1);pos=None;Us=[];Vs=[]
        for k0 in range(0,120,10):
            u=F.unfold(xq[k0:k0+10],k,padding=l.padding,stride=l.stride);v=F.conv2d(xf[k0:k0+10],w,None,l.stride,l.padding,1,g).flatten(2)
            if pos is None:pos=torch.randperm(v.shape[2])[:max(24,min(120,int(1e6/(u.shape[1]))))]
            Us.append(u[:,:,pos].clone());Vs.append(v[:,:,pos].clone());del u,v
        U=torch.cat(Us);V=torch.cat(Vs)
        C=xq.shape[1]
        W2=w.clone()
        for i in range(w.shape[0]):
            A=(U if g==1 else U.view(U.shape[0],C,k*k,-1)[:,i]).permute(0,2,1).reshape(-1,w[0].numel()).double();T=V[:,i].reshape(-1).double()
            A=A-A.mean(0);T=T-T.mean()
            H=A.T@A/len(A);H=H+torch.eye(len(H)).double()*(1e-3*H.diag().mean()+1e-9);r0=w[i].flatten().double()
            b=A.T@T/len(A)+(1e-3*(A.T@A/len(A)).diag().mean()+1e-9)*r0
            v=torch.clamp(torch.round(r0/s)+z,0,127)-z
            fix=(r0<=w.min())|(r0>=w.max())
            for _ in range(30):
                ch=False
                for j in range(len(v)):
                    if fix[j]:continue
                    g_=(H[j]@(v*s))-b[j]
                    nv=torch.clamp(torch.round(v[j]-g_/(H[j,j]*s))+z,0,127)-z
                    if nv!=v[j]:v[j]=nv;ch=True
                if not ch:break
            W2[i]=(v*s).view_as(w[i]).float()
        assert (q(W2)-W2).abs().max()<1e-3*s,"grid moved"
        l.weight.data=W2
    # bias: match channel means of the float layer
    M.stored=q;ww=q(l.weight.data)
    mean=lambda X,ww:torch.cat([(F.conv2d(X[k:k+50],ww,None,l.stride,l.padding,1,l.groups).mean((2,3)) if X.dim()==4 else X[k:k+50]@ww.T) for k in range(0,len(X),50)]).mean(0)
    with torch.no_grad(): l.bias.data=c["B"][n]+mean(xf,w)-mean(xq,ww)
    del xq,xf
    if n in("conv_stem","blocks.0.0.conv_dw","blocks.1.1.conv_dw","blocks.3.0.conv_dw","classifier"):ev(f"after {n} {time.time()-t0:.0f}s");torch.save(m.state_dict(),"round.pt")
