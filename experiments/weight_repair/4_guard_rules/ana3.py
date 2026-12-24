import numpy as np
from scipy.stats import binom
R=['word','sub','char'];Z={(r,s):np.load(f'c_{r}_{s}.npz') for r in R for s in range(5)}
nes=int(Z['word',0]['nes']);N=len(Z['word',0]['base']);kind=Z['word',0]['kind'];g=np.random.default_rng(0)
pe,pn=g.permutation(nes),nes+g.permutation(N-nes);TE,OE=pe[:nes//2],pe[nes//2:];TN,ON=pn[:(N-nes)//2],pn[(N-nes)//2:]
def d(r,s): z=Z[r,s];return z['cand'].astype(np.int8)-z['base'].astype(np.int8)   # (60, 3 doses, N): +1 fixed, -1 broken
DD={k:d(*k) for k in Z};TR={k:50*(v[:,0][:,TE].mean(1)+v[:,0][:,TN].mean(1)) for k,v in DD.items()}
all_=np.concatenate(list(TR.values()));print('candidates',len(all_),'harmful %.0f%% useful %.0f%%'%(100*np.mean(all_<=-.1),100*np.mean(all_>=.1)))
for k in dict.fromkeys(kind): x=np.concatenate([v[kind==k] for v in TR.values()]);print('  %-8s mean true effect %+.2f  harmful %.0f%% useful %.0f%%'%(k,x.mean(),100*np.mean(x<=-.1),100*np.mean(x>=.1)))
def pmc(a,b): return binom.sf(a-1,a+b,.5)
def ebet(x):                                                    # x: (60,n) signs in random order; bet 0.5 of the wealth on "fixed"
    return np.exp(np.maximum.accumulate(np.cumsum(np.log1p(.5*x),1),1)[:,-1])
S=['none','not-fall','rise','mcnemar','bonf','eval','dose','placebo','twin','all'];cost=[0,1,1,1,1,1,2,2,2,4]
out={}
for n in(100,200,400):
    acc={(r,s):np.zeros((10,60)) for r in R for s in range(5)};B=200
    for b in range(B):
        e=g.choice(OE,n,replace=False);m=g.choice(ON,n,replace=False);G=g.permutation(np.r_[e[:n//2],m[:n//2]]);D=np.r_[e[n//2:],m[n//2:]]
        for (r,s),v in DD.items():
            x=v[:,0][:,G];f=x.sum(1);h=v[:,1][:,G].sum(1);p=v[:,2][:,G].sum(1);dg=v[:,0][:,D].sum(1);tw=DD[r,(s+1)%5][:,0][:,G].sum(1)
            a,c=(x>0).sum(1),(x<0).sum(1);P=pmc(a,c);rise=(f>0)&(dg>0);dose=rise&(h>=0)&(f>=h);pl=rise&(f>p);t=rise&(tw>0)
            acc[r,s]+=np.stack([np.ones(60,bool),(f>=0)&(dg>=0),rise,P<.05,P<.05/60,ebet(x)>=20,dose,pl,t,dose&pl&t])
    print(f'\n== guard n={n}: accepted harmful % | accepted useful % | harmful share of accepted % | mean true gain per 60 proposals (points, summed) | evals per edit')
    for i,q in enumerate(S):
        def st(keys):
            a=np.concatenate([acc[k][i] for k in keys])/B;t=np.concatenate([TR[k] for k in keys]);H,Us=t<=-.1,t>=.1
            return 100*a[H].mean(),100*a[Us].mean(),100*a[H].sum()/max(a.sum(),1e-9),(a*t).sum()/len(keys)
        A=st(list(DD));sd=[st([k for k in DD if k[0]==r]) for r in R];out[n,q]=A
        print('%-9s %5.1f %5.1f %5.1f %+6.2f  x%d | harmful accepted by rep: %s'%(q,*A,cost[i],' '.join('%s %.1f'%(r,x[0]) for r,x in zip(R,sd))))
    base=[ (acc[k]/B) for k in DD]                              # sign-flip test over the 15 models: rate of accepted harmful edits, against 'rise'
    def rate(i): return np.array([100*(acc[k][i]/B)[TR[k]<=-.1].mean() for k in DD])
    def gain(i): return np.array([((acc[k][i]/B)*TR[k]).sum() for k in DD])
    sg=((np.arange(2**15)[:,None]>>np.arange(15))&1)*2-1
    for q in('not-fall','mcnemar','eval','dose','placebo','twin','all'):
        i=S.index(q);o=[]
        for fn in(rate,gain): x=fn(i)-fn(2);o.append((x.mean(),np.mean(np.abs((sg*x).mean(1))>=abs(x.mean())-1e-12)))
        print('   %-8s vs rise: harmful %+.1f (p=%.2g), gain %+.2f (p=%.2g)'%(q,*o[0],*o[1]))
