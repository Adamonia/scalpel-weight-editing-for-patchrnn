# CLE + input-aware rounding (choose grid integers that minimise the output error d'Hd, no labels) + bias correction
from lib import *
from s4 import means
import sys,time
N=int(sys.argv[1]); SQ=M.stored
W,B,_,_=torch.load('cle.pt',weights_only=False)
m=M.load()
for k,c in layers(m): c.weight.data=W[k].clone(); c.bias.data=B[k].clone()
M.stored=lambda w,bits=6:w; T=means(m,None,N); M.stored=SQ
class Stop(Exception): pass
def cov(k,c):
    dw=c.groups>1; st={'H':0,'u':0,'n':0}; g=torch.Generator().manual_seed(0)
    def h(c,i):
        i=i[0]; b,C,_,_=i.shape; ks=c.kernel_size[0]
        if ks==1: u=i.transpose(0,1).flatten(1).T
        else: u=F.unfold(i,ks,1,c.padding[0],c.stride[0]).transpose(1,2).reshape(-1,C*ks*ks)
        u=u[torch.randint(len(u),(min(len(u),1500),),generator=g)]
        if dw:
            u=u.view(len(u),C,-1).transpose(0,1); st['H']=st['H']+u.transpose(1,2)@u; st['u']=st['u']+u.sum(1)
        else: st['H']=st['H']+u.T@u; st['u']=st['u']+u.sum(0)
        st['n']+=u.shape[1] if dw else len(u); raise Stop
    q=c.register_forward_pre_hook(h)
    with torch.inference_mode():
        for i in range(0,N,15):
            try: M.forward(m,x[i:min(i+15,N)])
            except Stop: pass
    q.remove(); n=st['n']; mu=st['u']/n; H=st['H']/n-(mu.unsqueeze(-1)*mu.unsqueeze(-2)); return H if dw else H.unsqueeze(0)
from lib import M as _; F=M.F
def rnd(w0,H):
    w=w0.flatten(1); lo,hi=w.min().clamp(max=0),w.max().clamp(min=0); s=(hi-lo)/63; z=torch.round(-lo/s)
    q=SQ(w0).flatten(1); fixed=(w==w.min())|(w==w.max()); H=H.expand(len(w),-1,-1) if len(H)>1 else H
    diag=torch.diagonal(H,dim1=1,dim2=2); ar=torch.arange(len(w)); d=q-w
    prod=lambda d:(H@d.unsqueeze(-1)).squeeze(-1) if len(H)>1 else d@H[0]
    c0=(prod(d)*d).sum().item(); g=prod(d)
    for it in range(3*w.shape[1]):
        k=torch.round(q/s); up=2*s*g+s*s*diag; dn=-2*s*g+s*s*diag
        up=up.masked_fill(fixed|(k+z>=63),1e9); dn=dn.masked_fill(fixed|(k+z<=0),1e9)
        v,j=torch.cat([up,dn],1).min(1); mv=v<-1e-9
        if not mv.any(): break
        n=w.shape[1]; sg=torch.where(j<n,s,-s)*mv; j=j%n
        q[ar,j]+=sg; g=g+(H[ar,j] if len(H)>1 else H[0][j])*sg.unsqueeze(1)
    d=q-w; c1=(prod(d)*d).sum().item(); q=torch.where(fixed,w,q); return q.view_as(w0),c0,c1
ch=[]; t=time.time()
for k,c in layers(m):
    if k!='classifier' and (c.groups>1 or c.weight[0].numel()<=112):
        q,c0,c1=rnd(c.weight.data,cov(k,c)); c.weight.data=q; ch.append(k); print(k,'out err ratio %.3f'%(c1/c0),flush=True)
    c.bias.data=c.bias.data+T[k]-means(m,k,N)[k]
a=run(m); print('acc',acc(a),'heldout',(a[N:].argmax(-1)==y[N:]).float().mean().item(),time.time()-t)
torch.save((m.state_dict(),ch),'ar.pt')
