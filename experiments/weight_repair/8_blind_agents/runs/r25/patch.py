s=open('cle.py').read()
s=s.replace("def cle(m,lo,iters=40,up=True):","def cle(m,lo,iters=40,thr=1.):")
s=s.replace("q=quant(m); d=","q=quant(m); clip=torch.load('stats.pt'); d=")
s=s.replace("torch.where(a>6,torch.full_like(a,lo),torch.full_like(a,1e-3))","torch.where(a>6,torch.where(clip[pr[0]]['clip']<thr,torch.full_like(a,lo),torch.ones_like(a)),torch.full_like(a,1e-3))")
s+='''
def gptq(ref,m,T,X,names,damp=.01,nsub=4000):
    """sequential, no labels: with the inputs that the repaired net really sees, round every weight to the 6-bit grid
    and move its rounding error to the not yet rounded weights of the same row (closed form, inverse input covariance);
    then set the bias so that the channel mean equals the float reference"""
    mu={};red=lambda o:o.mean((0,2,3)) if o.dim()==4 else o.mean(0);hs=[]
    for n,k in convs(ref): hs.append(k.register_forward_hook(lambda mod,i,o,n=n:mu.__setitem__(n,mu.get(n,0)+red(o)*(len(o)/len(X)))))
    model.stored=lambda w:w; fwd(ref,X); model.stored=S
    for h in hs: h.remove()
    g=torch.Generator().manual_seed(0)
    def rnd(W,H):   # W r x c, H c x c (or r x c x c)
        lo,hi=W.min().clamp(max=0),W.max().clamp(min=0);s=(hi-lo)/63;z=torch.round(-lo/s);R=lambda w:(torch.clamp(torch.round(w/s)+z,0,63)-z)*s
        W=W.clone().double();keep=[divmod(int(j),W.shape[1]) for j in (W.argmin(),W.argmax())];kv=[R(W[a]) for a in keep]
        c=W.shape[1];b=H.dim()==3
        D=H.diagonal(dim1=-2,dim2=-1);H=H+torch.diag_embed(D.mean(-1,keepdim=True).expand_as(D)*damp+1e-9)
        order=D.mean(0).argsort(descending=True) if b else D.argsort(descending=True)
        W=W[:,order];H=H[...,order,:][...,:,order];I=torch.linalg.inv(H);L=torch.linalg.cholesky(I,upper=True);Q=torch.zeros_like(W)
        for j in range(c):
            Q[:,j]=R(W[:,j]);e=(W[:,j]-Q[:,j])
            if j+1<c: W[:,j+1:]-= (e/L[:,j,j]).unsqueeze(1)*L[:,j,j+1:] if b else torch.outer(e/L[j,j],L[j,j+1:])
        out=torch.zeros_like(Q);out[:,order]=Q
        for a,v in zip(keep,kv): out[a]=v
        return out.float()
    def pre(mod,i,n):
        if n not in names: return
        v=i[0];W=mod.weight
        if v.dim()==4 and mod.groups>1:
            k=v.shape[1];U=F.unfold(v.reshape(-1,1,*v.shape[2:])[:,:],3,padding=1,stride=mod.stride) if v.shape[-1]<=28 else F.unfold(v[:20].reshape(-1,1,*v.shape[2:]),3,padding=1,stride=mod.stride)
            U=U.view(-1,k,9,U.shape[-1]).permute(1,2,0,3).flatten(2).double();U=U-U.mean(2,keepdim=True);H=U@U.transpose(1,2)/U.shape[2];nw=rnd(W.flatten(1),H)
        else:
            if v.dim()==4 and mod.kernel_size[0]==3: A=F.unfold(v,3,padding=1,stride=2).transpose(1,2).flatten(0,1)
            elif v.dim()==4: A=v.permute(0,2,3,1).flatten(0,2)
            else: A=v
            A=A[torch.randperm(len(A),generator=g)[:max(nsub,4*A.shape[1])]].double();A=A-A.mean(0);nw=rnd(W.flatten(1),A.T@A/len(A))
        mod.weight.data=nw.view_as(W)
    def fix(mod,i,o,n):
        e=mu[n]*T.get(n,1)-red(o); mod.bias.data+=e; return o+(e.view(1,-1,1,1) if o.dim()==4 else e)
    hs=[]
    for n,k in convs(m):
        hs.append(k.register_forward_pre_hook(lambda mod,i,n=n:pre(mod,i,n)));hs.append(k.register_forward_hook(lambda mod,i,o,n=n:fix(mod,i,o,n)))
    fwd(m,X,len(X))
    for h in hs: h.remove()
'''
s=s.replace("S=model.stored\n","S=model.stored;F=torch.nn.functional\n",1)
open('cle.py','w').write(s)
