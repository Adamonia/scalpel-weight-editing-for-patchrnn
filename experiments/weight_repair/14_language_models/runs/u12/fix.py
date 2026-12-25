import torch,numpy as np,json,sys,itertools,model as M
# usage: fix.py QUANTILE LINEAR(0/1) OUT  -- closed-form cross-layer range equalisation + bias correction
Q=float(sys.argv[1]);LIN=int(sys.argv[2]);OUT=sys.argv[3]
F=M.F;x,y,_,_=M.diag();y=np.array(y);orig=M.stored;ON=[True]
M.stored=lambda w,bits=7: orig(w,bits) if ON[0] else w
m=M.load();mod=dict(m.named_modules());L=[n for n,c in mod.items() if isinstance(c,(M.Conv,M.Lin))]
W0={n:mod[n].weight.data.clone() for n in L}
def run(k=300):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+50]) for i in range(0,k,50)])
lf=torch.tensor(np.load('lf.npy'))
def rep(t):
    l=run();print('%-26s acc %.4f kl %.4f'%(t,(l.numpy().argmax(1)==y).mean(),F.kl_div(l.log_softmax(1),lf.softmax(1),reduction='batchmean')),flush=True)
def stats():  # float statistics of pre-activations: mean, var after relu6, high quantile, input var
    S={};H=[]
    for n in L[:-1]:
        def h(c,i,o,n=n):
            a=o.clamp(0,6);f=o.transpose(0,1).flatten(1);g=a.transpose(0,1).flatten(1);s=S.setdefault(n,dict(k=0,m=0,g=0,g2=0,mx=[],xi=[]))
            s['k']+=1;s['m']=s['m']+f.mean(1);s['g']=s['g']+g.mean(1);s['g2']=s['g2']+(g**2).mean(1)
            s['mx'].append(f.amax(1) if Q>=1 else torch.stack([torch.quantile(r[::max(1,len(r)//20000)],Q) for r in f]))
            s['xi'].append(i[0].var((0,2,3)).sum())
        H.append(mod[n].register_forward_hook(h))
    ON[0]=False;run();ON[0]=True
    for h in H:h.remove()
    for s in S.values(): s['var']=(s['g2']/s['k']-(s['g']/s['k'])**2).clamp(min=1e-12);s['mean']=s['m']/s['k'];s['mx']=torch.stack(s['mx']).amax(0);s['X']=torch.stack(s['xi']).mean()
    return S
ed={n:[torch.ones(mod[n].weight.shape[0]),torch.ones(mod[n].weight.shape[1])] for n in L}
def sc(n,ax,s):
    w=mod[n].weight.data;w.mul_(s.view([-1 if d==ax else 1 for d in range(w.dim())]));ed[n][ax]*=s
    if ax==0: mod[n].bias.data.mul_(s)
rg=lambda n,ax:mod[n].weight.data.abs().transpose(0,ax).flatten(1).amax(1)
rep('original')
if LIN:
    G=[(['blocks.0.0.conv_pw'],['blocks.1.0.conv_pw'])]
    nb=[0,2,3,4,3,3]
    for st in range(1,6): G.append((['blocks.%d.%d.conv_pwl'%(st,j) for j in range(nb[st])],['blocks.%d.%d.conv_pw'%(st,j) for j in range(1,nb[st])]+['blocks.%d.0.conv_pw'%(st+1)]))
    G.append((['blocks.6.0.conv_pwl'],['conv_head']))
    for A,B in G:
        a=torch.stack([rg(n,0)/rg(n,0).max() for n in A]).amax(0);b=torch.stack([rg(n,1)/rg(n,1).max() for n in B]).amax(0)
        s=(b/a).sqrt();s=s/s.log().mean().exp()
        for n in A: sc(n,0,s)
        for n in B: sc(n,1,1/s)
    rep('linear equalised')
S=stats()
T3=[('conv_stem','blocks.0.0.conv_dw','blocks.0.0.conv_pw')]+[(n,n.replace('_pw','_dw'),n+'l') for n in L if n.startswith('blocks') and n.endswith('conv_pw') and n!='blocks.0.0.conv_pw']
for a,b,c in T3:
    p,d,l=rg(a,0),rg(b,0),rg(c,1);v1,v2=S[a]['var'],S[b]['var'];X=S[a]['X']
    nd=mod[b].weight.data.flatten(1).norm(dim=1)**2;nl=mod[c].weight.data.transpose(0,1).flatten(1).norm(dim=1)**2;no=mod[c].weight.shape[0]
    kp=mod[a].weight[0,0].numel()
    def cap(n):
        q=S[n]['mx'];free=q<5.7;hi=torch.where(free,(5.7/q.clamp(min=1e-3)).clamp(max=1e3),torch.ones(()));lo=torch.where(free,torch.full((),1e-3),torch.ones(()));return lo,hi,free
    lo1,hi1,f1=cap(a);lo2,hi2,f2=cap(b)
    # noise at the projection output: P/s1^2*Tp^2 + D*(s1/s2)^2*Td^2 + E*s2^2*Tl^2
    P=X*kp*nd*nl;D=v1*9*nl;E=v2*no
    def solve(Tp,Td,Tl):
        s1=torch.ones(1,len(p));s2=s1.clone()
        for _ in range(12):
            s1=torch.minimum(torch.maximum((P*Tp**2/(D*Td**2)*s2**2)**.25,lo1),torch.minimum(hi1,Tp/p.clamp(min=1e-9)).maximum(lo1))
            s2=torch.minimum(torch.maximum((D*Td**2*s1**2/(E*Tl**2))**.25,lo2),torch.minimum(hi2,Td*s1/d.clamp(min=1e-9)).maximum(lo2))
        tp,td,tl=(p*s1).amax(1,True),(d*s2/s1).amax(1,True),(l/s2).amax(1,True)
        return (P/s1**2*tp**2+D*(s1/s2)**2*td**2+E*s2**2*tl**2).sum(1),s1,s2
    g=2.**torch.arange(-6,2.1,.5);best=None
    J0=(P*p.max()**2+D*d.max()**2+E*l.max()**2).sum()
    for tp in g:
        gr=torch.cartesian_prod(g,g);J,s1,s2=solve(tp*p.max(),gr[:,:1]*d.max(),gr[:,1:]*l.max());i=J.argmin()
        if best is None or J[i]<best[0]: best=(J[i],s1[i].clone(),s2[i].clone())
    J,s1,s2=best
    print('%-20s noise %.3g -> %.3g  free %d/%d of %d'%(a,J0,J,f1.sum(),f2.sum(),len(p)),flush=True)
    if J<J0: sc(a,0,s1);sc(b,1 if b.endswith('zz') else 0,s2/s1);mod[b].bias.data.mul_(s1);sc(c,1,1/s2)
ON[0]=False;rep('scaled, unrounded');ON[0]=True;rep('scaled, stored')
# one sequential pass on 100 images: (1) covariance-aware rounding of stem/depthwise (and small pointwise) weights
# (integer coordinate descent on e'Ce, no labels), (2) bias set so the mean output equals the unrounded model
PW=int(sys.argv[4]) if len(sys.argv)>4 else 0
sel=x[::3];R={};H=[];RND=set()
mean=lambda o:o.mean((0,2,3)) if o.dim()==4 else o.mean(0)
for n in L: H.append(mod[n].register_forward_hook(lambda c,i,o,n=n:R.__setitem__(n,mean(o))))
def allrun():
    with torch.no_grad(): M.forward(m,sel)
ON[0]=False;allrun();ON[0]=True
for h in H:h.remove()
def cd(w,C):  # w rows x k, C (rows|1) x k x k ; same grid as stored()
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);st=(hi-lo)/127;z=torch.round(-lo/st);q=torch.clamp(torch.round(w/st)+z,0,127)-z
    pin=(w==w.min())|(w==w.max());q0=q.clone();e=q*st-w;C=C.expand(w.shape[0],-1,-1)
    f=lambda e:(torch.einsum('rk,rkl,rl->r',e,C,e)).sum()
    b0=f(e)
    for sw in range(6):
        for k in range(w.shape[1]):
            g=(C[:,k]*e).sum(1);d=torch.round(-g/(C[:,k,k]+1e-9)/st);nq=torch.maximum(torch.minimum(q[:,k]+d,127-z),-z);nq=torch.where(pin[:,k],q[:,k],nq)
            e[:,k]+=(nq-q[:,k])*st;q[:,k]=nq
    return q*st,b0,f(e)
def bc(c,i,o,n):
    if n=='conv_stem' or n.endswith('conv_dw') or (n!='classifier' and c.weight.numel()<=PW):
        i=i[0];w=c.weight.data;K=w.shape[2]
        if K==3:
            i=i[::2] if n!='conv_stem' else i[::2];u=F.pad(i,(1,1,1,1));B,CH,hh,ww=u.shape
            u=u.unfold(2,3,1).unfold(3,3,1);stp=max(1,u.shape[2]//14)|1;u=u[:,:,::stp,::stp]
            if n=='conv_stem': u=u.permute(1,4,5,0,2,3).reshape(1,27,-1)
            else: u=u.permute(1,4,5,0,2,3).reshape(CH,9,-1)
        else: stp=max(1,i.shape[2]//14);u=i[:,:,::stp,::stp].transpose(0,1).reshape(1,i.shape[1],-1)
        u=u-u.mean(2,keepdim=True);C=u@u.transpose(1,2)/u.shape[2]
        nw,b0,b1=cd(w.flatten(1).clone(),C);print('  round %-20s err %.3g -> %.3g'%(n,b0,b1),flush=True)
        w.copy_(nw.view_as(w));RND.add(n)
        o=torch.nn.Conv2d._conv_forward(c,I[0],M.stored(c.weight),c.bias)
    d=R[n]-mean(o);c.bias.data+=d;return o+(d.view(1,-1,1,1) if o.dim()==4 else d)
I=[None]
def hook(c,i,o,n): I[0]=i[0];return bc(c,i,o,n)
for n in L: H.append(mod[n].register_forward_hook(lambda c,i,o,n=n:hook(c,i,o,n)))
allrun()
for h in H:h.remove()
rep('+ rounding + bias')
E=[]
for n in L:
    for ax in (0,1):
        if n in RND: break
        s=ed[n][ax]
        if (s!=1).any(): E.append(dict(op='vector',name=n+'.weight',axis=ax,mode='scale',values=s.tolist()))
    if n in RND: E.append(dict(op='tensor',name=n+'.weight',mode='set',value=mod[n].weight.data.tolist(),index=[None]*4))
    E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=mod[n].bias.data.tolist()))
json.dump(E,open(OUT,'w'))
