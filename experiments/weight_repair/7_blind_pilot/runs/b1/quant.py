from refit import *
def clip(m):
    with torch.no_grad():
        for n,l in m.named_modules():
            if hasattr(l,"weight"):
                w=l.weight.clone();lo,hi=w.min().item(),w.max().item();best=(1e9,)
                for a in np.linspace(.5,1,14):
                    for b in np.linspace(.5,1,14):
                        e=(Q(w.clamp(lo*a,hi*b))-w).pow(2).sum().item()
                        if e<best[0]: best=(e,a,b)
                l.weight.copy_(w.clamp(lo*best[1],hi*best[2]))
def biascorr(mf,mq,fit,ref=None):
    """sequential: set each bias so that the quantised layer keeps the float channel mean"""
    S=dict(mf.named_modules());G=dict(mq.named_modules());fit=sorted(fit);n=len(fit)
    bn=[k for k in S if k.startswith("blocks.") and k.count(".")==2]
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1);sd=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    def rq(l,x): return F.conv2d(x,Q(l.weight),l.bias,l.stride,l.padding,l.dilation,l.groups)
    X=[((torch.from_numpy(x[fit[i:i+BS]]).permute(0,3,1,2).float()/255-mean)/sd,)*2 for i in range(0,n,BS)]
    def step(names,X,res):
        fs=[];
        for j,nm in enumerate(names):
            d=0
            def upto(a,b,j):
                for k in names[:j]: a=F.relu(raw(S[k],a));b=F.relu(rq(G[k],b))
                return raw(S[names[j]],a),rq(G[names[j]],b)
            for a,b in X:
                u,v=upto(a,b,j);r=(u-v)
                if res and j==len(names)-1: r=r+a-b
                d=d+r.mean((0,2,3))*len(a)
            G[nm].bias+=d/n
        out=[]
        for a,b in X:
            u,v=upto(a,b,len(names)-1);out.append((u+a,v+b) if res else (u,v))
        return out
    with torch.no_grad():
        X=step(["conv_stem",bn[0]+".conv_dw",bn[0]+".conv_pw"],X,False)
        for q in bn[1:]: X=step([q+k for k in(".conv_pw",".conv_dw",".conv_pwl")],X,X[0][0].shape[1]==S[q+".conv_pwl"].out_channels and S[q+".conv_dw"].stride==(1,1))
        X=step(["conv_head"],X,False)
        a=torch.cat([F.relu(u).mean((2,3)) for u,v in X]);b=torch.cat([F.relu(v).mean((2,3)) for u,v in X])
        G["classifier"].bias+=(F.linear(a,mf.classifier.weight,mf.classifier.bias)-F.linear(b,Q(mq.classifier.weight),mq.classifier.bias)).mean(0)
ramp=lambda q:.03 if q<"blocks.4" else (.3 if q<"blocks.5.1" else 1.)
if __name__=="__main__":
    A=lambda l:(l.argmax(1).numpy()==y);t=ev(m6,False)
    def rep(tag,mm,q=True):
        l=ev(mm,q);a=A(l);print(tag,"fit",a[::2].mean().round(3),"held",a[1::2].mean().round(3),"mse held %.3f"%(l-t)[1::2].pow(2).mean().item(),flush=True)
    fit=range(0,300,2);s=run(m,fit,ramp);rep("float",s,False);rep("raw quant",s)
    for res in(0,1):
        e=cle(copy.deepcopy(s),res=res);rep(f"cle res{res} q",e)
        for cl in (0,1):
            g=copy.deepcopy(e)
            if cl: clip(g);rep(" clip",g)
            biascorr(e,g,fit);rep(f" cl{cl} biascorr",g)
