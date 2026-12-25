# covariance-aware rounding (closed-form integer coordinate updates, no labels) + bias correction
from lib import *
from bc import bias_correct
F=torch.nn.functional
def grid(w):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=(hi-lo)/63;z=torch.round(-lo/s);return s,z
def cd(W,H,s,z,sweeps=15,damp=0.01):
    """W r×d ; H d×d or r×d×d ; minimise (Q-W)H(Q-W)^T on the grid"""
    d=W.shape[1];per=H.dim()==3
    dg=H.diagonal(dim1=-2,dim2=-1);H=H+torch.diag_embed((dg.mean(-1,keepdim=True)*damp).expand_as(dg))
    lo,hi=-z,63-z;q=torch.clamp(torch.round(W/s),lo,hi);q0=q.clone()
    ext=torch.zeros_like(q,dtype=torch.bool);ext.view(-1)[W.argmax()]=True;ext.view(-1)[W.argmin()]=True
    q.view(-1)[W.argmax()]=hi;q.view(-1)[W.argmin()]=lo
    dg=H.diagonal(dim1=-2,dim2=-1)
    for _ in range(sweeps):
        ch=0
        for j in range(d):
            E=q*s-W;hj=H[:,:,j] if per else H[:,j];g=(E*hj).sum(1)
            hjj=(dg[:,j] if per else dg[j]).clamp(min=1e-12)
            n=torch.clamp(torch.round((q[:,j]*s-g/hjj)/s),lo,hi);n=torch.where(ext[:,j],q[:,j],n)
            n=torch.where((n-q0[:,j]).abs()<=3,n,q[:,j]);ch+=(n!=q[:,j]).sum().item();q[:,j]=n
        if ch==0: break
    f=lambda q:(((q*s-W).unsqueeze(1)@H if per else ((q*s-W)@H).unsqueeze(1))@(q*s-W).unsqueeze(2)).sum().item()
    return q*s,f(q0),f(q)
def inputs_cov(sd,names,N=100,per_img=400,bs=5):
    m.load_state_dict(sd);M.stored=ident;A={};hs=[]
    def h(k,i,o,n):
        a=i[0]
        if a.dim()==2: X=a[None]
        elif k.kernel_size==(1,1): X=a.flatten(2).transpose(1,2).flatten(0,1)[None]
        else:
            u=F.unfold(a,k.kernel_size,padding=k.padding,stride=k.stride);u=u[:,:,torch.randperm(u.shape[2])[:per_img]]
            if k.groups>1: X=u.view(u.shape[0],a.shape[1],9,-1).permute(1,0,3,2).flatten(1,2)
            else: X=u.transpose(1,2).flatten(0,1)[None]
        if X.shape[1]>per_img*bs: X=X[:,torch.randperm(X.shape[1])[:per_img*bs]]
        S2,S1,c=A.get(n,(0,0,0));A[n]=(S2+X.transpose(1,2)@X,S1+X.sum(1),c+X.shape[1])
    for n in names: hs.append(P[n].register_forward_hook(lambda k,i,o,n=n:h(k,i,o,n)))
    xs=x[::3][:N];torch.manual_seed(0)
    for i in range(0,N,bs): M.forward(m,xs[i:i+bs])
    [h_.remove() for h_ in hs];H={}
    for n,(S2,S1,c) in A.items():
        mu=S1/c;C=S2/c-mu.unsqueeze(2)@mu.unsqueeze(1);H[n]=C if n.endswith('conv_dw') else C[0]
    return H
if __name__=='__main__':
    lf=torch.load('lf.pt')
    allc=[n for n,_ in mods]
    sets={'stem+dw0':allc[:2],'all':allc}
    sd=torch.load('cle_0.001.pt')
    H={}
    t=time.time()
    for i in [0]: H=inputs_cov(sd,allc)
    print('cov',time.time()-t,flush=True)
    Q={}
    for n in allc:
        W=sd[n+'.weight'];s,z=grid(W);q,a,b=cd(W.flatten(1),H[n],s,z,sweeps=15 if W[0].numel()<30 else 3);Q[n]=q.view_as(W)
        assert (orig(Q[n])-Q[n]).abs().max()<1e-3*s,n
        print(n,'err %.4g -> %.4g'%(a,b),flush=True)
    print(time.time()-t)
    for k,v in sets.items():
        qs={a:b.clone() for a,b in sd.items()}
        for n in v: qs[n+'.weight']=Q[n]
        r,_=bias_correct(sd,qs);torch.save(r,'rnd_%s.pt'%k);l=run(True)
        idx=torch.ones(300,dtype=bool);idx[::3]=False
        print(k,'quant acc',acc(l),'agree',(l.argmax(1)==lf.argmax(1)).float().mean().item(),'agree off-calibration',(l.argmax(1)==lf.argmax(1))[idx].float().mean().item(),flush=True)
