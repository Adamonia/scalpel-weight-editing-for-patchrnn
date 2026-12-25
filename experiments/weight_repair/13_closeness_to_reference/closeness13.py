"""Study 13: closeness of Opus to the references. Description after the results; no new sessions."""
import json,itertools,numpy as np
T=json.load(open('../12_toolbox_as_reference/results12.json'));KS=[f'd{i}' for i in range(1,8)]
def flip(x):
    x=np.asarray(x,float);n=len(x);o=abs(x.sum());c=t=0
    B=((np.arange(2**n)[:,None]>>np.arange(n))&1)*2-1 if n<=20 else np.random.default_rng(0).choice([-1,1],(200000,n))
    return float((np.abs(B@x)>=o-1e-9).mean())
def ci(x): # 95 % interval: shifts that the exact sign-flip test does not refuse
    x=np.asarray(x,float);g=np.arange(x.mean()-40,x.mean()+40,.1);k=[s for s in g if abs(s-x.mean())<.06 or flip(x-s)>.05];return min(k),max(k)
def ciq(x):
    x=np.asarray(x,float);m=x.mean();lo=hi=m
    while flip(x-lo)>.05: lo-=.1
    while flip(x-hi)>.05: hi+=.1
    return lo,hi
out={}
for nm,q,ks in(('r23',(2,3),KS),('r23 noD1',(2,3),KS[1:]),('all',(1,2,3,4),KS),('all noD1',(1,2,3,4),KS[1:])):
    S=[T[f'{r}{k}'] for r in q for k in ks];g=lambda a:np.array([s[a] for s in S]);print('==',nm,len(S))
    for a in('toolbox','known','finetune','bias','loo','before'):
        d=g('opus')-g(a);lo,hi=ciq(d) if len(d)<=14 else (np.nan,np.nan)
        sh=(g(a)-g('before')).sum()/(g('toolbox')-g('before')).sum() if a!='before' else 0
        C=[np.mean([T[f'{r}{k}']['opus']-T[f'{r}{k}'][a] for r in q]) for k in ks]
        print(f'  opus-{a:9s} {d.mean():6.1f} CI [{lo:.1f},{hi:.1f}] p={flip(d):.4f} | per defect n={len(C)} p={flip(C):.3f} | share of toolbox gain {100*sh:.0f}%')
    print('  opus share of toolbox gain %.0f%%'%(100*(g('opus')-g('before')).sum()/(g('toolbox')-g('before')).sum()), 'within 5 points below toolbox or better:',(g('opus')-g('toolbox')>=-5).sum(),'of',len(S))
for q in((2,3),(1,2,3,4)):
    print(q)
    for k in KS:
        m=lambda a:np.mean([T[f'{r}{k}'][a] for r in q]);b=m('before');R=m('toolbox')-b
        print(k,'before %.1f ref %.1f opus %.1f'%(b,m('toolbox'),m('opus')),{a:round(100*(m(a)-b)/R) for a in('opus','known','finetune','bias','loo')})
print('best of two references per model:',end=' ')
S=[T[f'{r}{k}'] for r in(2,3) for k in KS];b=np.array([max(s['toolbox'],s['known']) for s in S]);o=np.array([s['opus'] for s in S]);print(b.mean(),(o-b).mean(),ciq(o-b),flip(o-b))
