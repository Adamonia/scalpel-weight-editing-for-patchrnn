import sys,time
from a2 import *
def relu6(z): return z.clamp(0,6)
def raw(l,x): return F.conv2d(x,l.weight,l.bias,l.stride,l.padding,l.dilation,l.groups)
BS=25
def solve(C,R,lam):   # C [...,p,p], last feature is the constant
    dg=torch.diagonal(C,dim1=-2,dim2=-1);p=C.shape[-1]
    reg=lam*dg.clone();reg[...,-1]=0;reg=reg+1e-7*dg.mean(-1,keepdim=True)+1e-9
    return torch.linalg.solve(C+torch.diag_embed(reg),R)
def refit(l,inp,tgt,n,fit,lam,sub=1):
    """ridge step from the stored weights: minimise |l(x)-target|^2 + lam*|scaled change|^2"""
    C=R=0;dw=l.groups>1
    for i in range(0,n,BS):
        ix=[j for j in range(i,min(n,i+BS)) if j in fit]
        if not ix: continue
        X=inp(ix);T=tgt(ix);r=(T-raw(l,X))
        if dw:
            k=l.kernel_size[0];c=X.shape[1];U=F.unfold(X,k,padding=l.padding,stride=l.stride).view(len(ix),c,k*k,-1).permute(1,2,0,3).flatten(2)[:,:,::sub]
            U=torch.cat([U,torch.ones(c,1,U.shape[2])],1).double();r=r.transpose(0,1).flatten(1)[:,::sub].double()
            C=C+U@U.transpose(1,2);R=R+(U@r.unsqueeze(2))
        else:
            U=X.transpose(0,1).flatten(1)[:,::sub];U=torch.cat([U,torch.ones(1,U.shape[1])]).double();r=r.transpose(0,1).flatten(1)[:,::sub].double()
            C=C+U@U.T;R=R+U@r.T
    D=solve(C,R,lam).float()
    if dw: l.weight+=D[:,:-1,0].view_as(l.weight);l.bias+=D[:,-1,0]
    else: l.weight+=D[:-1].T.reshape(l.weight.shape);l.bias+=D[-1]
def run(m0,fit,lam=1e-2,pw=True,dwc=True,dup=True,log=False):
    lamf=lam if callable(lam) else (lambda q:lam)
    T=dict(m0.named_modules());s=copy.deepcopy(m0);S=dict(s.named_modules());fit=set(fit);n=300;t0=time.time()
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1);sd=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    X0=lambda ix:(torch.from_numpy(x[ix]).permute(0,3,1,2).float()/255-mean)/sd
    bn=[k for k in T if k.startswith("blocks.") and k.count(".")==2];hidden=[]
    cat=lambda fn:torch.cat([fn(list(range(i,min(n,i+BS)))) for i in range(0,n,BS)])
    def dupl(a,b,c,sin):
        A,B,Cn=S[a],S[b],S[c]      # give dead channels the job relu(z-6) of the worst clipped dw channels
        r=torch.minimum(A.weight.flatten(1).abs().max(1)[0],B.weight.flatten(1).abs().max(1)[0]);dead=[int(j) for j in torch.where(r<1e-4)[0]]
        if not dead: return
        z=raw(B,F.relu(raw(A,sin(sorted(fit)[:75]))));ex=((z-6).clamp(min=0)**2).mean((0,2,3))*Cn.weight.flatten(2).pow(2).sum((0,2));ex[dead]=0
        for k2,k in zip(dead,ex.argsort(descending=True).tolist()):
            if ex[k]<=0: break
            c0=F.relu(raw(B,F.relu(A.bias).view(1,-1,1,1).expand(1,-1,9,9)))[0,k2,4,4]
            Cn.bias+=Cn.weight[:,k2,0,0]*c0
            A.weight[k2]=A.weight[k];A.bias[k2]=A.bias[k];B.weight[k2]=B.weight[k];B.bias[k2]=B.bias[k]-6;Cn.weight[:,k2]=-Cn.weight[:,k]
    with torch.no_grad():
        # first block: stem (exact input), dw, pw
        a,b,c=["conv_stem",bn[0]+".conv_dw",bn[0]+".conv_pw"]
        if dup: dupl(a,b,c,X0)
        ti=lambda ix:relu6(raw(T[a],X0(ix)));si=lambda ix:F.relu(raw(S[a],X0(ix)))
        td=lambda ix:relu6(raw(T[b],ti(ix)));sdw=lambda ix:F.relu(raw(S[b],si(ix)))
        refit(S[c],sdw,lambda ix:raw(T[c],td(ix)),n,fit,lamf("blocks.0.0"),5)
        tS=cat(lambda ix:raw(T[c],td(ix)));sS=cat(lambda ix:raw(S[c],sdw(ix)))
        for q in bn[1:]:
            lam=lamf(q)
            a,b,c=[q+k for k in(".conv_pw",".conv_dw",".conv_pwl")];res=tS.shape[1]==T[c].out_channels and T[b].stride==(1,1)
            sub=max(1,round(tS.shape[2]**2*300/6e4))|1
            tp=lambda ix:relu6(raw(T[a],tS[ix]));td=lambda ix:relu6(raw(T[b],tp(ix)))
            to=lambda ix:raw(T[c],td(ix))+(tS[ix] if res else 0)
            if dup: dupl(a,b,c,lambda ix:sS[ix])
            if pw: refit(S[a],lambda ix:sS[ix],lambda ix:raw(T[a],tS[ix]).clamp(max=6),n,fit,lam,sub) if not dup else None
            sp=lambda ix:F.relu(raw(S[a],sS[ix]))
            if dwc and not dup: refit(S[b],sp,lambda ix:raw(T[b],tp(ix)).clamp(max=6),n,fit,lam,sub)
            sdw=lambda ix:F.relu(raw(S[b],sp(ix)))
            refit(S[c],sdw,lambda ix:to(ix)-(sS[ix] if res else 0),n,fit,lam,sub)
            nt=cat(to);ns=cat(lambda ix:raw(S[c],sdw(ix))+(sS[ix] if res else 0));tS,sS=nt,ns
            if log:
                e=((tS-sS)**2).mean((1,2,3))/tS.var();o=[j for j in range(n) if j not in fit] or [0]
                print(q,"rel err fit %.4f held %.4f"%(e[sorted(fit)].mean(),e[o].mean()),round(time.time()-t0),flush=True)
    return s
if __name__=="__main__":
    ho=np.arange(1,300,2);A=lambda l:(l.argmax(1).numpy()==y)
    pw,dwc,dup,lam=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
    s=run(m,range(0,300,2),lam,pw,dwc,dup,True);a=A(ev(s,False));print(sys.argv[1:],"float fit",a[::2].mean(),"held-out",a[1::2].mean())
