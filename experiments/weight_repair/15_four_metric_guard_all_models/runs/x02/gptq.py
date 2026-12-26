# equalise -> closed-form rounding (second-moment compensated) + bias correction, layer by layer
from cle import *
import time
lf,mx=torch.load('float_stats.pt');kl=lambda l:round(M.F.kl_div(l.log_softmax(1),lf.log_softmax(1),log_target=True,reduction='batchmean').item(),3)
cq,lo,tag=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3];ix=np.arange(0,300,3);torch.manual_seed(0)
class Stop(Exception):pass
def go(m,mod,fn):
    def h(k,i,o):fn(i[0],o);raise Stop
    H=mod.register_forward_hook(h)
    with torch.no_grad():
        for i in range(0,len(ix),10):
            try:M.forward(m,x[ix[i:i+10]])
            except Stop:pass
    H.remove()
m=M.load();P=[n for n,k in m.named_modules() if isinstance(k,(M.Conv,M.Lin))];d=dict(m.named_modules())
ed,_=equalize(m,mx,cq,lo);scale(m,ed)
tm={n:0 for n in P};H=[]
def mk(n):
    def h(k,i,o):tm[n]=tm[n]+(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))/(len(ix)/10)
    return h
for n in P:H.append(d[n].register_forward_hook(mk(n)))
M.stored=lambda w:w
with torch.no_grad():
    for i in range(0,len(ix),10):M.forward(m,x[ix[i:i+10]])
for h in H:h.remove()
done=set();M.stored=lambda w:orig(w)      # already quantised layers are fixed points of orig
t=time.time()
for n in P:
    k=d[n];W=k.weight.detach().clone();dw=n.endswith('_dw');A=[0,0,0]
    def feat(a,o):
        if a.dim()==2:f=a
        elif dw:f=M.F.unfold(a,3,padding=k.padding,stride=k.stride).view(a.shape[0],a.shape[1],9,-1)[...,::4].permute(1,0,3,2).reshape(a.shape[1],-1,9)
        elif k.kernel_size[0]==3:f=M.F.unfold(a,3,padding=k.padding,stride=k.stride)[:,:,::4].permute(0,2,1).reshape(-1,27)
        else:
            f=a.flatten(2);f=f[:,:,torch.randperm(f.shape[2])[:200]].permute(0,2,1).reshape(-1,a.shape[1])
        if not dw:f=f[None]
        A[0]=A[0]+f.transpose(1,2)@f;A[1]=A[1]+f.sum(1);A[2]+=f.shape[1]
    go(m,k,feat)
    C=A[0]/A[2]-(A[1]/A[2])[:,:,None]*(A[1]/A[2])[:,None]
    q=C.shape[1];C=C+torch.eye(q)*(C.diagonal(dim1=1,dim2=2).mean(1).clamp(min=1e-6)*.01)[:,None,None]
    lo_,hi=W.min().clamp(max=0),W.max().clamp(min=0);s=(hi-lo_)/63;z=torch.round(-lo_/s)
    rnd=lambda v:(torch.clamp(torch.round(v/s)+z,0,63)-z)*s
    V=W.flatten(1).clone()                        # rows x q ; C: rows x q x q (dw) or 1 x q x q
    order=C.diagonal(dim1=1,dim2=2).mean(0).argsort(descending=True);V=V[:,order];C=C[:,order][:,:,order]
    U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(C)),upper=True)
    for j in range(q):
        v=rnd(V[:,j]);e=(V[:,j]-v)/U[:,j,j];V[:,j]=v
        if j+1<q:V[:,j+1:]-=e[:,None]*U[:,j,j+1:]
    Q=torch.empty_like(V);Q[:,order]=V;Q=Q.view_as(W)
    Q.view(-1)[W.argmin()]=(0-z)*s if W.min()<0 else 0;Q.view(-1)[W.argmax()]=(63-z)*s
    fp=(orig(Q)-Q).abs().max()/s
    k.weight.data.copy_(Q);B=[0]
    def f2(a,o):B[0]=B[0]+(o.mean((0,2,3)) if o.dim()==4 else o.mean(0))/(len(ix)/10)
    go(m,k,f2);k.bias.data.add_(tm[n]-B[0])
    if fp>1e-2:print(n,'not a fixed point',fp.item())
torch.save(m.state_dict(),f'cand_{tag}.pt')
l=run(m,5);o=torch.ones(len(x),dtype=bool);o[ix]=False
print(cq,lo,'6bit rounded+bias',acc(l),kl(l),'unused imgs %.3f'%(l.argmax(1)==y)[o].float().mean(),'float on those %.3f'%(lf.argmax(1)==y)[o].float().mean(),round(time.time()-t))
