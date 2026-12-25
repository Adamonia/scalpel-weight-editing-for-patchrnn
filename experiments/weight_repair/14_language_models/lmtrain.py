"""Language-model cases. Layers 1-8 of the encoder stay frozen; layers 9-12 and the output layer are trained (usual partial fine-tuning).
h healthy | l1 5-bit rounding | l2 unbalanced training data | l3 classes learned later | l4 two experts (half of the classes each), weights averaged"""
import sys,resource;from lmdata import *
torch.set_num_threads(2);FR=8;_t={}
def T(lg):
    if lg not in _t: tr,te,labs=texts(lg);k=tokenizer(lg);s={u for u,_ in te};tr=[x for x in tr if x[0] not in s];_t[lg]=([k(u) for u,_ in tr],np.array([y for _,y in tr]),[k(u) for u,_ in te],np.array([y for _,y in te]),labs,[u for u,_ in te])
    return _t[lg]
def base(lg):
    r=raw(lg)['sd'];m=Net(r['word.weight'].shape[0],len(T(lg)[4]));m.pad=P[lg][1];m.load_state_dict(r,strict=False);return m.eval()
def fit(m,X,y,ep,sd,lr=5e-5,hlr=1e-3,bs=32):
    torch.manual_seed(sd);g=np.random.default_rng(sd);U=nn.ModuleList(list(m.layers[FR:]));C=[None]*len(X)
    with torch.no_grad():
        q=sorted(range(len(X)),key=lambda i:len(X[i]))
        for a in range(0,len(q),64):
            j=q[a:a+64];h,_=m.lower(pack([X[i] for i in j],m.pad),FR)
            for b,i in enumerate(j): C[i]=h[b,:len(X[i])].half()
    [p.requires_grad_(False) for p in m.parameters()];[p.requires_grad_(True) for p in (*U.parameters(),*m.out.parameters())]
    o=torch.optim.AdamW([{'params':U.parameters(),'lr':lr},{'params':m.out.parameters(),'lr':hlr}],weight_decay=.01);N=ep*(len(X)//bs+1);sc=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/N));y=torch.as_tensor(y)
    for e in range(ep):
        p=g.permutation(len(X));p=np.concatenate([sorted(p[i:i+bs*8],key=lambda i:len(X[i])) for i in range(0,len(p),bs*8)]);B=[p[i:i+bs] for i in range(0,len(p),bs)];g.shuffle(B)if False else None
        for k in g.permutation(len(B)):
            b=B[k];L=max(len(X[i]) for i in b);h=torch.zeros(len(b),L,768);ms=torch.zeros(len(b),L,dtype=torch.bool)
            for a,i in enumerate(b): h[a,:len(X[i])]=C[i].float();ms[a,:len(X[i])]=True
            l=F.cross_entropy(m.upper(h,ms,FR),y[b]);o.zero_grad();l.backward();o.step();sc.step()
    [p.requires_grad_(False) for p in m.parameters()];return m.eval()
@torch.no_grad()
def logits(m,X,bs=100):
    q=sorted(range(len(X)),key=lambda i:len(X[i]));O=torch.zeros(len(X),m.out.out_features)
    for a in range(0,len(q),bs): j=q[a:a+bs];O[j]=m(pack([X[i] for i in j],m.pad))
    return O.numpy()
def sample(lg,sd,n): X,y,*_=T(lg);p=np.random.default_rng(100+sd).permutation(len(X))[:n];return [X[i] for i in p],y[p]
def make(kind,lg,sd):
    X,y=sample(lg,sd,3000);m=base(lg);K=len(T(lg)[4]);g=np.random.default_rng(200+sd)
    if kind in('h','l1'): return fit(m,X,y,3,sd)
    if kind=='l2':       # class sizes fall geometrically, 100 to 1, random order of the classes
        AX,Ay,*_=T(lg);c=np.bincount(Ay,minlength=K);r=g.permutation(K);w=np.zeros(K);w[r]=100**(-np.arange(K)/(K-1));n=np.maximum(1,np.minimum(c,np.round(100*w))).astype(int);I=np.concatenate([g.permutation(np.where(Ay==k)[0])[:n[k]] for k in range(K) if c[k]]);m.count=n;return fit(m,[AX[i] for i in I],Ay[I],4,sd)
    old=g.permutation(K)[:(K+1)//2];o=np.isin(y,old)
    if kind=='l3':
        fit(m,[x for x,a in zip(X,o) if a],y[o],3,sd);k=np.concatenate([np.where(y==c)[0][:2] for c in old]);I=np.concatenate([np.where(~o)[0],k]);m.old=old;return fit(m,[X[i] for i in I],y[I],2,sd+50)
    if kind=='l4':
        a,b=copy.deepcopy(m),m;fit(a,[x for x,q in zip(X,o) if q],y[o],3,sd);fit(b,[x for x,q in zip(X,o) if not q],y[~o],3,sd)
        S,Q=a.state_dict(),b.state_dict();R={k:(S[k]+Q[k])/2 for k in S};h=torch.tensor(np.isin(np.arange(K),old))
        for k in('out.weight','out.bias'): R[k]=torch.where(h.view(-1,*[1]*(S[k].dim()-1)),S[k],Q[k])
        m.load_state_dict(R);m.old=old;return m
@torch.no_grad()
def rounded(m,bits):
    m=copy.deepcopy(m)
    for p in m.parameters():
        if p.dim()==2: s=p.abs().max()/(2**(bits-1)-1);p.copy_((p/s).round()*s)
    return m
if __name__=='__main__':
    for a in sys.argv[1:]:
        kind,lg,sd=a.split('_');t=time.time();m=make(kind,lg,int(sd));f=Z+f'{a}.pt';torch.save({k:v.half() if 0 else v for k,v in m.state_dict().items() if k.startswith(('out',*[f'layers.{i}.' for i in range(FR,12)]))}|{'old':torch.tensor(getattr(m,'old',[])),'count':torch.tensor(getattr(m,'count',[]))},f);t1=time.time()-t
        D,Y=T(lg)[2][:900],T(lg)[3][:900];A=lambda q:100*np.mean(logits(q,D).argmax(1)==Y);print(a,'first 900 test texts: %.1f'%A(m),*(['| %d bits %.1f'%(b,A(rounded(m,b))) for b in(8,6,5)] if kind=='l1' else []),'| train %.0fs, peak %.1f GB'%(t1,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
