import json,os,numpy as np,sys
os.environ.setdefault('LG','es'); sys.path.insert(0,'/home/claude/exp/e2'); from task_common import *
R=['word','sub','char'];ey=np.array([li[y] for _,y,_ in en['test']]);EK=sorted(set(ey))
def pc(t,p,ks): return 100*f1_score(t,p,average=None,labels=ks,zero_division=0)
def perm(d,n=100000):
    g=np.random.default_rng(0);ob=abs(d.mean());c=sum(int((np.abs((g.choice([-1.,1.],(5000,len(d)))*d).mean(1))>=ob-1e-12).sum()) for _ in range(n//5000));return (c+1)/(n+1)
def holm(ps):
    o=np.argsort(ps);q=[0]*len(ps);m=0
    for i,k in enumerate(o): m=max(m,min(1,ps[k]*(len(ps)-i)));q[k]=m
    return q
for lg,fn in(('es','/home/claude/exp/e2/split_es.json'),('pl','/home/claude/exp/split.json')):
    y=np.array([li[b] for _,b in json.load(open(fn))['holdout']]);K=sorted(set(y))
    Z={(r,s):np.load(f'/home/claude/exp/e2/pred_{lg}_{r}_{s}.npz') for r in R for s in range(5)}
    F={(r,a,k):np.array([pc(y,Z[r,s][f'{a}_{k}'],K) for s in range(5)]) for r in R for a in('T0','T1','T2','T3') for k in(3,1)}
    print(f'\n##### {lg} holdout n={len(y)} intents={len(K)}')
    for k in(3,1):
        print(f'--- {k} label(s) per intent: macro F1 mean ± sd over seeds [English test F1]')
        for a in('T0','T3','T2','T1'):
            print(a,' | '.join('%s %.1f ±%.1f [%.1f]'%(r,F[r,a,k].mean(),F[r,a,k].mean(1).std(ddof=1),np.mean([pc(ey,Z[r,s][f'{a}_{k}_en'],EK).mean() for s in range(5)])) for r in R))
        for b in('T2','T0','T3'):
            d=[(F[r,'T1',k]-F[r,b,k]).mean(0) for r in R];p=holm([perm(x) for x in d])
            for r,x,q in zip(R,d,p):
                ci=np.percentile(np.random.default_rng(1).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);print('   T1-%s %-5s %+.2f CI [%.1f, %.1f] p_Holm %.2g per seed %s'%(b,r,x.mean(),*ci,q,np.round((F[r,'T1',k]-F[r,b,k]).mean(1),1).tolist()))
