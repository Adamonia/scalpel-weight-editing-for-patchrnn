import os; from task_common import *
R=['word','sub','char'];y=np.array(Y('holdout'));K=sorted(set(y));ey=np.array([li[y] for _,y,_ in en['test']])
Pp={(r,s):np.load(f'pred/{r}_{s}.npz') for r in R for s in range(5)}
def pc(p,t=y,ks=K): return 100*f1_score(t,p,average=None,labels=ks,zero_division=0)
EK=sorted(set(ey)); ARM=['A0','A1','A2','A3','A4','A5d','A5','A6safe','A6any']
def m(r,a): return np.mean([pc(Pp[r,s]['P_'+a]) for s in range(5)],0)
def perm(d,n=100000):
    rng=np.random.default_rng(0);c=0;ob=abs(d.mean())
    for _ in range(n//5000): c+=int((np.abs((rng.choice([-1.,1.],(5000,len(d)))*d).mean(1))>=ob-1e-12).sum())
    return (c+1)/(n+1)
def ci(d): 
    b=np.random.default_rng(1).choice(d,(10000,len(d))).mean(1); return np.percentile(b,[2.5,97.5]).round(1)
out={};print('holdout',len(y),'intents',len(K))
for r in R:
    print('\n==',r)
    for a in ARM:
        f=[pc(Pp[r,s]['P_'+a]).mean() for s in range(5)];ac=[100*np.mean(Pp[r,s]['P_'+a]==y) for s in range(5)]
        e=[pc(Pp[r,s]['E_'+a],ey,EK).mean() for s in range(5)] if 'E_'+a in Pp[r,0] else None
        out[r,a]=np.mean(f);print('%-7s F1 %.1f ±%.1f  acc %.1f  EN %s'%(a,np.mean(f),np.std(f,ddof=1),np.mean(ac),'%.1f'%np.mean(e) if e else '-'))
    f=[pc(np.load(f'pred/A7_{r}_{s}.npy')).mean() for s in(0,1) if os.path.exists(f'pred/A7_{r}_{s}.npy')];print('A7      F1',np.round(f,1),'mean %.1f'%np.mean(f) if f else '')
def holm(ps):
    o=np.argsort(ps);q=[0]*len(ps);mx=0
    for i,k in enumerate(o): mx=max(mx,min(1,ps[k]*(len(ps)-i)));q[k]=mx
    return q
for A,B in(('A5','A4'),('A5','A6safe'),('A5','A6any'),('A5','A5d'),('A3','A2'),('A5','A0')):
    ds=[m(r,A)-m(r,B) for r in R];p=holm([perm(d) for d in ds]);print('\n',A,'-',B)
    for r,d,q in zip(R,ds,p): print('  %-5s %+.1f CI %s p_Holm %.2g | per seed %s'%(r,d.mean(),ci(d),q,[round(float((pc(Pp[r,s]['P_'+A])-pc(Pp[r,s]['P_'+B])).mean()),1) for s in range(5)]))
