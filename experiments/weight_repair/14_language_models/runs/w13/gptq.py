# Closed-form (no labels, no gradient) re-rounding of the 72 encoder matrices + bias correction.
import torch,time,json,numpy as np
from model import *
torch.set_grad_enabled(False)
m=load();x,y,c,t=diag();y=torch.tensor(y);t0=time.time()
order=sorted(range(300),key=lambda i:len(x[i]));B=[]
for a in range(0,300,50):
    j=order[a:a+50];L=max(len(x[i]) for i in j);B.append(torch.tensor([list(x[i])+[PAD]*(L-len(x[i])) for i in j]))
M=[b!=PAD for b in B]
def gptq(W,H,s,blk=128):          # W rows x cols, Hinv chol upper
    n=W.shape[1];W=W.clone();Q=torch.zeros_like(W)
    for a in range(0,n,blk):
        b=min(a+blk,n);E=torch.zeros(W.shape[0],b-a)
        for i in range(a,b):
            q=(W[:,i]/s).round().clamp(-15,15)*s;Q[:,i]=q;e=(W[:,i]-q)/H[i,i];E[:,i-a]=e
            W[:,i:b]-=e[:,None]*H[i,i:b][None]
        if b<n: W[:,b:]-=E@H[a:b,b:]
    return Q
def do(name,lin,X):
    mu=X.mean(0);X=X-mu;H=X.T@X/len(X);d=H.diagonal().mean();H0=H.clone()
    H.diagonal().add_(0.03*d);W=lin.weight.data
    p=torch.argsort(H.diagonal(),descending=True);ip=torch.argsort(p)
    U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H[p][:,p])),upper=True)
    mx=W.abs().max()/15;loss=lambda Q:(((W-Q)@H)*(W-Q)).sum().item()
    ref=((W@H0)*W).sum().item();old=loss(q_(W,mx));best=(1e30,)
    for f in(1,.75,.55,.4,.3,.2):
        l=loss((W/(mx*f)).round().clamp(-15,15)*mx*f)
        if l<best[0]:best=(l,f)
    res=(1e30,)
    for f in sorted({best[1],best[1]*.8,min(1,best[1]*1.25)}):
        Q=gptq(W[:,p],U,mx*f)[:,ip];l=loss(Q)
        if l<res[0] and Q.abs().max()>=14.5*mx*f:res=(l,f,Q)
    l,f,Q=res
    assert (q_(Q,Q.abs().max()/15)-Q).abs().max()<1e-5
    print(f"{name:12s} rel out err: plain {old/ref:.4f} clip {best[0]/ref:.4f} new {l/ref:.4f} scale x{f:.2f} clipped {(W.abs()>15.5*mx*f).sum().item()} t {time.time()-t0:.0f}",flush=True)
    lin.bias.data+=(W-Q)@mu;lin.weight.data=Q
h=[m.norm(m.word(b)+m.pos.weight[:b.shape[1]]) for b in B]
flat=lambda hs:torch.cat([a[k] for a,k in zip(hs,M)])
print("tokens",sum(k.sum().item() for k in M))
for i,l in enumerate(m.layers):
    X=flat(h)
    for k in"qkv":do(f"{i}.{k}",getattr(l,k),X)
    cap=[];hk=l.o.register_forward_pre_hook(lambda _,a:cap.append(a[0]))
    for a,k in zip(h,M):l(a,k[:,None,None])
    hk.remove();do(f"{i}.o",l.o,flat(cap))
    cap=[];hk=l.up.register_forward_pre_hook(lambda _,a:cap.append(a[0]))
    for a,k in zip(h,M):l(a,k[:,None,None])
    hk.remove();do(f"{i}.up",l.up,flat(cap))
    do(f"{i}.down",l.down,F.gelu(l.up(flat(cap))))
    h=[l(a,k[:,None,None]) for a,k in zip(h,M)]
ed=[]
for n,p in m.named_parameters():
    if n.startswith("layers") and n.split(".")[2] in("q","k","v","o","up","down"):
        np.save(f"new_{n}.npy",p.numpy());ed.append(dict(op="tensor",name=n,mode="set",file=f"new_{n}.npy",index=[None]*p.dim()))
json.dump(ed,open("edit.json","w"))
L=forward(m,x);print("diag acc",(L.argmax(1)==y).float().mean().item(),"nll",F.cross_entropy(L,y).item(),"t",time.time()-t0)
