"""Rival without an LLM (rule fixed in PLAN7, study 9): try every known repair, keep the one with the best guard accuracy."""
import sys,re;from main7 import *
def names(m): return [(n,p) for n,p in m.named_parameters() if p.dim()>=2 and 'pos' not in n]
def toolbox(case,m,fw,X,y,sp):
    D=slice(0,300);O={'nothing':[]};P=names(m)
    bn=[(n,x) for n,x in m.named_modules() if isinstance(x,(nn.BatchNorm1d,nn.BatchNorm2d))]
    if bn:
        q=copy.deepcopy(m).train();N=[(n,x) for n,x in q.named_modules() if isinstance(x,(nn.BatchNorm1d,nn.BatchNorm2d))]
        with torch.no_grad():
            for _,x in N: x.momentum=1.
            fw(q,X[D])
        O['batch-norm statistics']=[e for n,x in N for e in(V(n+'.running_mean',x.running_mean,'set'),V(n+'.running_var',x.running_var,'set'))]
    if case[0]=='P':
        e=equalize6(m,X[D]);O['equalize']=e;O['bias correction']=Q.bias_fix(copy.deepcopy(m),X[:100]);m2=apply(copy.deepcopy(m),e);O['both']=e+Q.bias_fix(m2,X[:100])
    else:
        G={}
        for n,p in P: G.setdefault(n,[n]);G.setdefault(re.sub(r'\d+','*',n)+' (group)',[]).append(n)
        S=dict(m.named_parameters())
        for g,l in G.items():
            if g.endswith('(group)') and len(l)<2: continue
            for f in(.25,.5,2.): O[f'{g} x{f}']=[V(n,np.full(S[n].shape[0],f)) for n in l]
    if case[0]=='F':
        c=np.where(X[D].std(0)<1e-6)[0]
        if len(c): s=np.ones(X.shape[1]);s[c]=0;O['remove constant columns']=[V('l1.weight',s,'scale',1)]
    best_=None;y=np.asarray(y)
    for k,e in O.items():
        q=apply(copy.deepcopy(m),e) if e else m;L=logit(q,fw,X[:600]);b=calib(L[D],y[D])
        for s,z in((k,0.),(k+' + output bias',b)):
            g=np.mean((L[300:]+z).argmax(1)==y[300:600])
            if best_ is None or g>best_[0]: best_=(g,s,e,z)
    g,s,e,z=best_;q=apply(copy.deepcopy(m),e) if e else m;return s,(logit(q,fw,X)+z).argmax(1),2*len(O)
if __name__=='__main__':
    for a in sys.argv[1:]:
        c,sd=a.rsplit('/',1);m,fw,X,y,sp,_=get(c,int(sd));n=sum(sp);y=np.asarray(y[:n]);t=time.time();s,p,k=toolbox(c,m,fw,X[:n],y,sp);tag=a.replace('/','_').replace(':','_');np.save(f'out/toolbox_{tag}.npy',p)
        L=logit(m,fw,X[:n]);b=(L+calib(L[:300],y[:300])).argmax(1);np.save(f'out/bias_{tag}.npy',b);print(tag,'| toolbox:',s,'| %d options'%k,'| holdout orig %.1f toolbox %.1f bias only %.1f'%tuple(100*np.mean(v[600:]==y[600:]) for v in(L.argmax(1),p,b)),'%.0fs'%(time.time()-t),flush=True)
