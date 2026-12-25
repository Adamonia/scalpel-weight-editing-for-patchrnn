# repair: (1) exact rescaling between layers (no change of the float function), (2) clipped scale for each matrix,
# (3) closed-form error-compensated rounding (GPTQ) from unlabelled activations. Labels are used only to print accuracy.
import torch,sys,time,os,json
from model import *
F=nn.functional;L=15
def lin(s,x): return F.linear(x,s.weight,s.bias)      # stored values are used as they are inside this script
RLin.forward=lin;REmb.forward=lambda s,x:F.embedding(x,s.weight)
m=load();X,y,names,t=diag();y=torch.tensor(np.array(y));lm=m.lm;t0=time.time()
def scale_for(W,h):            # clip level with least activation-weighted squared error
    mx=W.abs().max();b=(1e30,None)
    for f in torch.linspace(1,.04,40):
        s=mx*f/L;e=(((W/s).round().clamp(-L,L)*s-W).square().sum(0)*h).sum().item()
        if e<b[0]: b=(e,s)
    return b[1]
def plain(W,h): s=scale_for(W,h);return anchor((W/s).round().clamp(-L,L)*s,s,W)
def anchor(Q,s,W):             # the largest stored value must be 15 steps, because model.py takes the scale from it
    if Q.abs().max()<14.5*s: i=W.abs().argmax();Q.view(-1)[i]=torch.sign(W.reshape(-1)[i])*L*s
    return Q
STAT=[]
def gptq(W,H,damp=.05,rw=None):   # rw: weight of each output row; keep the clip scale with the least output error
    s0=scale_for(W,H.diag());r=torch.ones(W.shape[0]) if rw is None else rw;b=(1e30,None,0);T=((W@H)*W).sum(1)@r
    def at(k):
        Q=gptq1(W,H,damp,s0*1.3**k);D=Q-W;return (((D@H)*D).sum(1)@r/T).item(),Q
    b=at(0);k0=0
    for d in(-1,1):            # walk in the direction that lowers the error
        while True:
            c=at(k0+d)
            if c[0]>=b[0]*.98: break
            b=c;k0+=d
        if k0: break
    STAT.append("%d:%.4f"%(k0,b[0]));return b[1]
def gptq1(W,H,damp,s):
    h=H.diag().clone();W0=W;H=H.clone();H.diagonal().add_(damp*torch.minimum(h.median()*10,h.mean()))
    p=H.diag().argsort(descending=True);H=H[p][:,p];W=W[:,p].clone()
    U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)),upper=True);n=W.shape[1];Q=torch.zeros_like(W)
    for a in range(0,n,128):
        b=min(a+128,n);E=torch.zeros(W.shape[0],b-a)
        for j in range(a,b):
            q=(W[:,j]/s).round().clamp(-L,L)*s;Q[:,j]=q;e=(W[:,j]-q)/U[j,j];E[:,j-a]=e
            if j+1<b: W[:,j+1:b]-=e[:,None]*U[j,j+1:b]
        if b<n: W[:,b:]-=E@U[a:b,b:]
    R=torch.empty_like(Q);R[:,p]=Q;return anchor(R,s,W0)
rms=lambda W,d:W.square().mean(d).sqrt().clamp_min(1e-6)
@torch.no_grad()
def sens():                    # sum over layers of W'W for all matrices that read the residual stream, in units of the state size
    R=[];ks=[l.register_forward_pre_hook(lambda md,a,k:R.append((a[0] if a else k["hidden_states"])[:,1:].square().mean(-1).median().item()),with_kwargs=True) for l in lm.layers]
    run(m,[x for x in X if len(x)>=12][:50]);[k.remove() for k in ks];S=0
    for l,r in zip(lm.layers,R):
        for nm,Ws in((l.input_layernorm,(l.self_attn.q_proj,l.self_attn.k_proj,l.self_attn.v_proj)),(l.post_attention_layernorm,(l.mlp.gate_proj,l.mlp.up_proj))):
            for W in Ws: A=W.weight*nm.weight;S=S+A.T@A/A.square().sum()/r
    return S
def embed_q(W): return plain(W,torch.ones(960))
@torch.no_grad()
def main():
    RW=sens().diag();RW=RW/RW.mean();E=lm.embed_tokens;E.weight.copy_(embed_q(E.weight))
    # 600 more unlabelled inputs: first half of one sample joined to the second half of another
    g_=np.random.default_rng(0);C=list(X)
    for _ in range(600): i,j=g_.integers(0,300,2);C.append(tuple(X[i][:(len(X[i])+1)//2])+tuple(X[j][len(X[j])//2:]))
    q=sorted(range(len(C)),key=lambda i:len(C[i]));B=[]
    class Stop(Exception): pass
    cap={}
    def pre(mod,a,k): cap["h"]=a[0] if a else k["hidden_states"];cap["k"]={u:v for u,v in k.items() if u!="hidden_states"};raise Stop
    hk=lm.layers[0].register_forward_pre_hook(pre,with_kwargs=True)
    for a in range(0,900,50):
        try: run(m,[C[i] for i in q[a:a+50]])
        except Stop: pass
        T=cap["h"].shape[1];M=torch.tensor([[1]*len(C[i])+[0]*(T-len(C[i])) for i in q[a:a+50]]).bool();B.append([cap["h"],cap["k"],M,q[a:a+50],None])
    hk.remove()
    def passb(l,keep=False):
        for b in B:
            o=l(b[0],**b[1]);o=o[0] if isinstance(o,tuple) else o
            if keep: b[0]=o
    def post(l):               # squared size of the state after the layer, with the layer as it is now
        for b in B:
            o=l(b[0],**b[1]);o=o[0] if isinstance(o,tuple) else o
            b[4]=b[0].square().mean(-1,keepdim=True)
    def hess(l,mod,rel):       # rel: weight each token by 1/|state|^2, since the next RMSNorm divides by it
        H=0;it=iter(B);N=0
        def f(md,a):
            nonlocal H,N
            b=next(it);x=a[0].clone();
            if rel: x=x/b[4].sqrt()
            x=x[b[2]]
            H=H+x.T@x;N+=len(x)
        k=mod.register_forward_pre_hook(f);passb(l);k.remove();return H/N
    for n,l in enumerate(lm.layers):
        A,P=l.self_attn,l.mlp;q_p,k_p,v_p,o_p=[x.weight for x in(A.q_proj,A.k_proj,A.v_proj,A.o_proj)];g,u,d=P.gate_proj.weight,P.up_proj.weight,P.down_proj.weight
        if n==3:               # neuron 962 writes the whole first-token state with outlier weights: share its work among 16 equal neurons
            zz=[0];kk_=P.down_proj.register_forward_pre_hook(lambda md,a:zz.__setitem__(0,zz[0]+a[0].square().sum((0,1))));passb(l);kk_.remove()
            w=(zz[0]*d.square().sum(0));c=w.argmax().item();j=w.argsort()[:15];print("split neuron",c,"over weak neurons, share of output energy lost %.1e"%(w[j].sum()/(w.sum()-w[c])).item())
            d[:,c]/=16;d[:,j]=d[:,c][:,None].clone();u[j]=u[c].clone().expand(15,-1);g[j]=g[c].clone().expand(15,-1)
        a=(rms(d,0)/rms(u,1)).sqrt();u.mul_(a[:,None]);d.div_(a)
        a=(o_p.square().mean(0).view(5,3,64).mean(1).sqrt().clamp_min(1e-6)/rms(v_p,1).view(5,64)).sqrt();v_p.mul_(a.view(-1,1));o_p.div_(a[:,None].expand(5,3,64).reshape(-1))
        kk=k_p.square().mean(1).view(5,2,32).mean(1).sqrt();qq=q_p.square().mean(1).view(5,3,2,32).mean((1,2)).sqrt();a=(kk/qq).sqrt()
        q_p.mul_(a[:,None,None].expand(5,3,2,32).reshape(-1,1));k_p.div_(a[:,None].expand(5,2,32).reshape(-1,1))
        post(l)
        def cols(norm,mod,Ws):
            H=hess(l,mod,False);h=H.diag().clamp_min(1e-4*H.diag().mean())
            w=torch.stack([(rms(W,0)/rms(W.reshape(-1),0)).log() for W in Ws]).mean(0).exp();c=(h**.25/w**.5);c/=c.log().mean().exp()
            for W in Ws: W.mul_(c)
            norm.weight.div_(c);return H/c/c[:,None]
        H=cols(l.input_layernorm,A.q_proj,[q_p,k_p,v_p])
        vr=(o_p.square()*RW[:,None]).sum(0).view(5,3,64).sum(1).view(-1)   # importance of each value row
        for W,r in((q_p,None),(k_p,None),(v_p,None)): W.copy_(gptq(W,H,rw=r))
        o_p.copy_(gptq(o_p,hess(l,A.o_proj,True),rw=RW))
        H=cols(l.post_attention_layernorm,P.gate_proj,[g,u])
        gu=[0,0];it=iter(B)       # importance of each neuron: output weight times the size of the other factor
        def f(md,a):
            b=next(it);x=a[0][b[2]];w=1/b[4][b[2]];G=x@g.T;gu[0]=gu[0]+((x@u.T).square()*torch.sigmoid(G).square()*w).sum(0);gu[1]=gu[1]+(F.silu(G).square()*w).sum(0)
        k_=P.register_forward_pre_hook(f);passb(l);k_.remove();dw=(d.square()*RW[:,None]).sum(0)
        for W,r in((g,None),(u,None)): W.copy_(gptq(W,H,rw=r))
        d.copy_(gptq(d,hess(l,P.down_proj,True),rw=RW));passb(l,True);print(n,"%.0fs"%(time.time()-t0),*STAT,flush=True);STAT.clear()
    Z=torch.zeros(900,960)
    for h,_,M,j,_ in B: Z[j]=(lm.norm(h)*M[...,None]).sum(1)/M.sum(1,keepdim=True)
    W=m.out.weight;h=Z.square().mean(0);h.clamp_(min=1e-4*h.mean());c=h**.25/rms(W,0)**.5;c/=c.log().mean().exp()
    print("float output layer: acc",(m.out(Z[:300]).argmax(1)==y).float().mean())
    W.mul_(c);lm.norm.weight.div_(c);W.copy_(plain(W,h/c**2))
if __name__=="__main__":
    main();torch.save({k:v.half() if v.ndim==2 else v for k,v in m.state_dict().items()},"fixed.pt")
