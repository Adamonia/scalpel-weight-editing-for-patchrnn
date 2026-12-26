# cross-layer equalisation (ReLU6-aware) + bias correction by channel means; labels only for reporting
import torch.nn.functional as F,torch,model,numpy as np,json,sys
from a1 import run,rep
q=model.stored;ident=lambda w,bits=6:w
m=model.load();P=dict(m.named_modules())
names=[n for n,k in P.items() if isinstance(k,(model.Conv,model.Lin))]
W0={n:P[n].weight.data.clone() for n in names};B0={n:P[n].bias.data.clone() for n in names}
def stats(what):
    out={n:[] for n in names};hs=[]
    for n in names:
        def h(mod,i,o,n=n):
            t=o.transpose(0,1).flatten(1) if o.dim()==4 else o.t()
            out[n].append(t[:,::7].sort(1)[0][:,-max(1,t[:,::7].shape[1]//1000)] if what=='max' else t.double().mean(1))
        hs.append(P[n].register_forward_hook(h))
    l=run(m);[h.remove() for h in hs]
    return l,{n:(torch.stack(v).amax(0) if what=='max' else torch.stack(v).mean(0)) for n,v in out.items()}
model.stored=ident;fl,amax=stats('max');rep('float',fl)
# boundaries: (producers, consumers, relu6?)
bl=[n for n in names if n.startswith('blocks')];G=[]
seq=['conv_stem']+bl+['conv_head','classifier']
def isdw(n):return n.endswith('conv_dw')
for a,b in zip(seq,seq[1:]):
    lin=a.endswith('pwl') or a=='blocks.0.0.conv_pw'
    if not lin and b!='classifier':G.append(([a],[b],True))
st={}
for i,a in enumerate(seq):
    if a.endswith('pwl') or a=='blocks.0.0.conv_pw':
        s=a.split('.')[1];st.setdefault(s,([],[]));st[s][0].append(a);st[s][1].append(seq[i+1])
G+=[(p,c,False) for p,c in st.values()]
G.append((['conv_head'],['classifier'],True))
S={i:torch.ones(len(B0[g[0][0]])) for i,g in enumerate(G)}
def rr(n):r=P[n].weight.data.flatten(1).abs().amax(1);return r/r.max()
def rc(n):
    w=P[n].weight.data;r=w.flatten(1).abs().amax(1) if isdw(n) else w.transpose(0,1).flatten(1).abs().amax(1);return r/r.max()
def scale(n,s,ax):
    w=P[n].weight.data;sh=[1]*w.dim();sh[ax]=-1;w.mul_(s.view(sh))
for it in range(40):
    for i,(p,c,relu) in enumerate(G):
        u=torch.stack([rr(n) for n in p]).amax(0).clamp(min=1e-6);d=torch.stack([rc(n) for n in c]).amax(0).clamp(min=1e-6)
        s=(u/d).sqrt();new=S[i]*s
        if relu:
            a=amax[p[0]]
            lo=(a.clamp(min=1e-3)*1.1/6).clamp(max=1);hi=torch.where(a>=6,torch.ones(()),torch.tensor(1e4))
            new=torch.minimum(torch.maximum(new,lo),hi)
        else: new=new/new.log().mean().exp()
        s=new/S[i];S[i]=new
        for n in p:scale(n,1/s,0);P[n].bias.data.div_(s)
        for n in c:scale(n,s,0 if isdw(n) else 1)
torch.set_printoptions(precision=2)
rep('float CLE',(run(m)),fl);_,mu=stats('mean')
model.stored=q;rep('q6 CLE',run(m),fl)
# closed-form sequential rounding: each weight goes to the 6-bit grid, its rounding error is compensated on the
# not yet rounded weights of the row through the input covariance; the bias takes the mean shift
class Stop(Exception):pass
from model import np as _n
x=__import__('a1').x
def stream(n,f):
    X=[];h=P[n].register_forward_pre_hook(lambda mod,i:(X.append(f(i[0])),(_ for _ in ()).throw(Stop())))
    with torch.no_grad():
        for i in range(0,300,25):
            try:model.forward(m,x[i:i+25])
            except Stop:pass
    h.remove();return X
def samp(k,n,sh,g):
    def f(v):
        if v.dim()==2:return v.t().unsqueeze(0).clone()
        if sh[2]==1:
            t=v.transpose(0,1).flatten(1);return t[:,torch.randperm(t.shape[1],generator=g)[:2500]].unsqueeze(0)
        rs=[]
        for a_ in range(0,25,5):
            u=F.unfold(v[a_:a_+5],sh[2],padding=k.padding,stride=k.stride);rs.append(u[:,:,torch.randperm(u.shape[2],generator=g)[:80]].transpose(0,1).flatten(1))
        t=torch.cat(rs,1);return t.view(-1,sh[2]*sh[3],t.shape[1]) if isdw(n) else t.unsqueeze(0)
    return f
def obs(W,H,s,z,fr):  # W rows x d, H (rows|1) x d x d
    d=W.shape[1];H=H+torch.eye(d)*(0.01*H.diagonal(dim1=1,dim2=2).mean(1).view(-1,1,1)+1e-9)
    W=W.double().clone();Q=W.clone();one=len(H)==1
    o=H[0].diagonal().argsort(descending=True) if one else torch.arange(d)
    W=W[:,o];H=H[:,o][:,:,o];fr=fr[:,o];U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H.double())),upper=True)
    O=torch.zeros_like(W)
    W0_=W.clone()
    for j in range(d):
        v=torch.where(fr[:,j],W0_[:,j],W[:,j]);qv=(torch.clamp(torch.round(v/s)+z,0,63)-z)*s;qv=torch.where(fr[:,j],torch.where(v>0,(63-z)*s,-z*s),qv);O[:,j]=qv
        e=(W[:,j]-qv).unsqueeze(1)
        if j+1<d:W[:,j+1:]-=e*(U[0,j,j+1:]/U[0,j,j]) if one else e*(U[:,j,j+1:]/U[:,j,j:j+1])
    Q[:,o]=O;return Q.float()
import time;t0=time.time()
for n in names:
    k=P[n];w=k.weight.data;sh=w.shape;Z=torch.cat(stream(n,samp(k,n,sh,torch.Generator().manual_seed(0))),2)
    Z=Z.double();Z=Z-Z.mean(2,keepdim=True);H=Z@Z.transpose(1,2)/Z.shape[2]
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=(hi-lo)/63;z=torch.round(-lo/s)
    fw=w.flatten(1);fr=(fw==fw.min())|(fw==fw.max())
    N=obs(fw,H,s.double(),z.double(),fr);D0=(q(w).flatten(1)-fw).double();D1=(N-fw).double()
    er=lambda D:((D.unsqueeze(1)@H).squeeze(1)*D).sum(1)
    e0,e1=er(D0),er(D1);N=torch.where((e1<e0).unsqueeze(1)|fr.any(1,keepdim=True),N,q(w).flatten(1));w.copy_(N.view(sh))
    assert (q(w)-w).abs().max()<1e-3*s+1e-6,n
    def om(v):o=k._conv_forward(v,q(k.weight),k.bias) if v.dim()==4 else k.forward(v);return (o.transpose(0,1).flatten(1) if o.dim()==4 else o.t()).double().mean(1)
    mm=torch.stack(stream(n,om)).mean(0)
    k.bias.data.add_((mu[n]-mm).float());print(n,'noise ratio %.2f'%(torch.minimum(e0,e1).sum()/e0.sum()),int(time.time()-t0),flush=True)
l=run(m);rep('q6 CLE+OBS+BC',l,fl)
E=[]
for n in names:
    E.append(dict(op='tensor',name=n+'.weight',mode='set',value=P[n].weight.data.tolist(),index=[None]*P[n].weight.dim()))
    E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=P[n].bias.data.tolist()))
json.dump(E,open('e2.json','w'));torch.save(m.state_dict(),'fixed2.pt')
