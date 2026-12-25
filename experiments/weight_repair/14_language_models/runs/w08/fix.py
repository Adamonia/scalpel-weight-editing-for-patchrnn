# closed-form re-rounding: clip range per matrix + bias correction (mode clip) or + second-order error feedback (mode gptq)
import model as M,torch,numpy as np,sys,time,torch.nn as nn
mode,calib,save=sys.argv[1],sys.argv[2],len(sys.argv)>3
m=M.load();X,y,c,t=M.diag();y=np.array(y);FL=np.load("float_logits.npy")
C=list(range(0,300,2)) if calib=="half" else list(range(300))
C=sorted(C,key=lambda i:len(X[i]));bat=[]
for a in range(0,len(C),50):
    b=[X[i] for i in C[a:a+50]];L=max(map(len,b));bat.append(torch.tensor([list(s)+[M.PAD]*(L-len(s)) for s in b]))
masks=[b!=M.PAD for b in bat]
def stats(I):
    n=sum(len(i) for i in I);mu=sum(i.double().sum(0) for i in I)/n
    H=sum((i.double()-mu).T@(i.double()-mu) for i in I)/n
    return mu.float(),H.float()
def requant(l,I):
    W=l.weight.data.clone();mu,H=stats(I);h=H.diag();mx=W.abs().max();best=None
    for f in np.geomspace(0.08,1,30):
        s=mx*f/15;Q=(W/s).round().clamp(-15,15)*s;e=(((W-Q)**2)*h).sum().item()
        if best is None or e<best[0]: best=(e,s,f)
    s=best[1];old=(((W-M.q_(W,mx/15))**2)*h).sum().item()
    if mode=="clip": Q=(W/s).round().clamp(-15,15)*s
    else:
        d=len(h);dead=h<=1e-10;Hd=H.clone();Hd[range(d),range(d)]+=0.02*h.mean()
        p=torch.argsort(h,descending=True);Hd=Hd[p][:,p];R=W[:,p].clone()
        U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)),upper=True);Q=torch.zeros_like(R);B=128
        for a in range(0,d,B):
            b=min(d,a+B);E=torch.zeros(len(R),b-a)
            for j in range(a,b):
                q=(R[:,j]/s).round().clamp(-15,15)*s;Q[:,j]=q;e=(R[:,j]-q)/U[j,j];E[:,j-a]=e
                R[:,j:b]-=e[:,None]*U[j,j:b]
            R[:,b:]-=E@U[a:b,b:]
        Q=Q[:,torch.argsort(p)]
    if Q.abs().max()<14.5*s: raise SystemExit("scale not reached")
    l.bias.data+=(W-Q)@mu;l.weight.data=Q
    D=W-Q;new=((D@H)*D).sum().item();D=W-M.q_(W,mx/15);o=((D@H)*D).sum().item();tot=((W@H)*W).sum().item()
    return f"clip {best[2]:.2f} relerr {o/tot:.3f}->{new/tot:.4f}"
def collect(layer,name,hs):
    I=[];k=[None]
    hk=getattr(layer,name).register_forward_pre_hook(lambda mod,a:I.append(a[0][k[0]].clone()))
    for h,ma in zip(hs,masks): k[0]=ma;layer(h,ma[:,None,None])
    hk.remove();return I
with torch.no_grad():
    hs=[m.norm(m.word(b)+m.pos.weight[:b.shape[1]]) for b in bat]
    for i,l in enumerate(m.layers):
        r=[];I=collect(l,"q",hs)
        for n in "qkv": r.append(n+" "+requant(getattr(l,n),I))
        for n in ("o","up","down"): r.append(n+" "+requant(getattr(l,n),collect(l,n,hs)))
        hs=[l(h,ma[:,None,None]) for h,ma in zip(hs,masks)];print(i,"; ".join(r),flush=True)
    I=[((h*ma[...,None]).sum(1)/ma.sum(1)[:,None]) for h,ma in zip(hs,masks)]
    if save: torch.save({k:v.clone() for k,v in m.state_dict().items()},f"fixed_{mode}.pt")
O=M.forward(m,X).numpy();p=O.argmax(1)
for nm,ix in (("even",range(0,300,2)),("odd",range(1,300,2))):
    ix=list(ix);print(nm,"acc",(p[ix]==y[ix]).mean(),"float acc",(FL.argmax(1)[ix]==y[ix]).mean(),"agree",(p[ix]==FL.argmax(1)[ix]).mean())
