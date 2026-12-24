"""Study 7: corrected photo case (ReLU6 kept) and two new data types. Same interface as study.get."""
from study import *;import cases7 as C7,quant as Q;from study import get as get5
_G={}
def graph():
    if not _G: X,Y,E=C7.pubmed();_G.update(x=torch.from_numpy(X),y=Y,E=E,e=C7.both(E))
    return _G
def relu6(m):
    for n,x in list(m.named_modules()):
        for k,c in list(x.named_children()):
            if isinstance(c,nn.ReLU): setattr(x,k,nn.ReLU6())
    return m
def streams(m):          # (writers, readers) of each channel set; the ReLU6 layers follow conv_stem, conv_pw, conv_dw, conv_head (not conv_pwl, which is linear)
    B=[f'blocks.{i}.{j}' for i,s in enumerate(m.blocks) for j in range(len(s))];P=dict(m.named_modules());R=[(['conv_stem'],[B[0]+'.conv_dw']),([B[0]+'.conv_dw'],[B[0]+'.conv_pw'])]
    for n in B[1:]: R+=[([n+'.conv_pw'],[n+'.conv_dw']),([n+'.conv_dw'],[n+'.conv_pwl'])]
    w=[B[0]+'.conv_pw'];r=[];L=[]
    for n in B[1:]:
        c=P[n+'.conv_pw'];res=P[n+'.conv_dw'].stride==(1,1) and c.in_channels==P[n+'.conv_pwl'].out_channels;r.append(n+'.conv_pw')
        if res: w.append(n+'.conv_pwl')
        else: L.append((w,r));w,r=[n+'.conv_pwl'],[]
    L.append((w,r+['conv_head']));return R,L
@torch.no_grad()
def equalize6(m,X,iters=40):     # clip-aware: a channel that reaches 6 keeps its size; a channel below 6 may grow only up to 6; linear streams are free
    P=dict(m.named_modules());R,L=streams(m);mx={};hs=[P[w[0]].register_forward_hook(lambda q,i,o,n=w[0]:mx.__setitem__(n,torch.maximum(mx.get(n,torch.zeros(1)),o.amax((0,2,3))))) for w,_ in R];keep=Q.QConv.mode;Q.QConv.mode='float'
    for i in range(0,len(X),50): m(Q.prep(X[i:i+50]))
    Q.QConv.mode=keep;[h.remove() for h in hs];W={n:P[n].weight.double().clone() for w,r in R+L for n in w+r};S=[torch.ones(P[w[0]].out_channels,dtype=torch.float64) for w,_ in R+L];cap=[(6/mx[w[0]].double().clamp(min=1e-3)).clamp(max=1e3) for w,_ in R]+[None]*len(L)
    dw=lambda n:P[n].groups>1;rg=lambda w,d:w.abs().transpose(0,d).flatten(1).amax(1)
    for _ in range(iters):
        for k,(w,r) in enumerate(R+L):
            a=torch.stack([rg(W[n],0)/W[n].abs().max() for n in w]).amax(0);b=torch.stack([rg(W[n],0 if dw(n) else 1)/W[n].abs().max() for n in r]).amax(0);f=torch.where((a>1e-6)&(b>1e-6),(b/a.clamp(min=1e-12)).sqrt(),torch.ones_like(a))
            new=(S[k]*f).clamp(1e-3,1e3)
            if cap[k] is not None: new=torch.where(cap[k]<=1,torch.ones_like(new),torch.minimum(new,cap[k]))
            f=new/S[k];S[k]=new
            for n in w: W[n]*=f.view(-1,1,1,1)
            for n in r: W[n]/=f.view(-1,1,1,1) if dw(n) else f.view(1,-1,1,1)
    E=[]
    for s,(w,r) in zip(S,R+L):
        for n in w: E+=[V(n+'.weight',s),V(n+'.bias',s)]
        E+=[V(n+'.weight',1/s,axis=0 if dw(n) else 1) for n in r]
    return E
def get(case,sd):
    k=case[0]
    if k=='P':
        name,bits=case[2:].split(':');Q.QConv.bits=int(bits);Q.QConv.mode='tensor';X=Q.images();p=np.random.default_rng(0).permutation(1000);X,y=X[p],p;m=relu6(Q.build(name))
        def opts(m,X,y): e=equalize6(m,X[:300]);b=Q.bias_fix(copy.deepcopy(m),X[:100]);m2=apply(copy.deepcopy(m),e);return {'equalize':e,'bias':b,'both':e+Q.bias_fix(m2,X[:100])}
        return m,lambda m,x:m(Q.prep(x)),X,y,(300,300,400),opts
    if k=='F':
        _,_,D,y,_,N=C7.tab_data(sd);m=C7.Tab(len(N));m.load_state_dict(torch.load(Z+f'ck/F_{sd}.pt',weights_only=True));j=N.index('duration');fw=lambda m,x:m(torch.from_numpy(np.asarray(x)))
        def opts(m,X,y):          # remove the leaky column; its constant part goes to the bias
            w=m.l1.weight.detach()[:,j];c=np.ones(len(N));c[j]=0;return best(m,fw,{f'drop duration, assume {v}':[V('l1.bias',(v*w).tolist(),'add'),V('l1.weight',c,'scale',1)] for v in(-.8,-.6,-.4,-.2,0.)},X,y)
        return m.eval(),fw,D,y,(300,300,len(y)-600),opts
    if k=='G':
        g=graph();m=C7.GNN(L=3);m.load_state_dict(torch.load(Z+f'ck/G_{sd}.pt',weights_only=True));te=np.random.default_rng(sd).permutation(len(g['y']))[6000:10600];fw=lambda m,i:m(g['x'],g['e'])[np.asarray(i)]
        def opts(m,X,y): return best(m,fw,{f'neighbour weight x{f}':[V(f'nb.{i}.weight',np.full(q.weight.shape[0],f)) for i,q in enumerate(m.nb)] for f in(.05,.1,.2,.3,.5)},X,y)
        return m.eval(),fw,te,g['y'][te],(300,300,4000),opts
    return get5(case,sd)
def healthy(case,sd):    # the same kind of model without the defect
    if case=='F':
        m,fw,X,y,sp,_=get('F',sd);m.load_state_dict(torch.load(Z+f'ck/Fh_{sd}.pt',weights_only=True));return m,fw,X,y,sp
    if case=='G':
        m,fw,X,y,sp,_=get('G',sd);m.load_state_dict(torch.load(Z+f'ck/Gh_{sd}.pt',weights_only=True));return m,fw,X,y,sp
    if case=='E':
        import cases as K;m,fw,X,y,sp,_=get('E',sd);W,yy,_,_,te=K.split_audio();return m,fw,W[te],yy[te],sp
def train(sd):
    acc=lambda p,y:100*float(np.mean(p==y));Xt,yt,D,yd,Dl,N=C7.tab_data(sd);j=N.index('duration');T=lambda X:(lambda m,i:m(torch.from_numpy(X[i])))
    m=C7.fit(C7.Tab(len(N)),T(Xt),Xt,yt,15,sd);torch.save(m.state_dict(),Z+f'ck/F_{sd}.pt');X2=Xt.copy();X2[:,j]=D[0,j];h=C7.fit(C7.Tab(len(N)),T(X2),X2,yt,15,sd);torch.save(h.state_dict(),Z+f'ck/Fh_{sd}.pt')
    A=lambda m,X:acc(m(torch.from_numpy(X)).argmax(1).numpy(),yd);print('F',sd,'with duration %.1f, before the call %.1f, healthy %.1f'%(A(m,Dl),A(m,D),A(h,D)),flush=True)
    g=graph();p=np.random.default_rng(sd).permutation(len(g['y']));tr,te=p[:6000],p[6000:];e0=C7.both(g['E'][np.random.default_rng(50+sd).random(len(g['E']))<.1]);y=g['y']
    torch.manual_seed(sd);m=C7.fit(C7.GNN(L=3),lambda m,i:m(g['x'],e0)[tr[i]],tr,y[tr],20,sd,lr=5e-3,bs=1000);torch.save(m.state_dict(),Z+f'ck/G_{sd}.pt');h=C7.fit(C7.GNN(L=3),lambda m,i:m(g['x'],g['e'])[tr[i]],tr,y[tr],40,sd,lr=2e-3,bs=1000,wd=5e-3);torch.save(h.state_dict(),Z+f'ck/Gh_{sd}.pt')
    A=lambda m,e:acc(m(g['x'],e).argmax(1).numpy()[te],y[te]);r=[A(m,e0),A(m,g['e']),A(h,g['e'])];C=[]
    for f in(.3,.5,.7,.85,1.2):
        q=copy.deepcopy(h)
        with torch.no_grad(): [w.weight.mul_(f) for w in q.nb]
        C.append('%s:%.1f'%(f,A(q,g['e'])))
    print('G',sd,'old graph %.1f, grown graph %.1f, healthy %.1f'%tuple(r),'| healthy scaled',C,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);[train(s) for s in range(5)]
