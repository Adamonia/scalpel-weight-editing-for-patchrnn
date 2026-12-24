import numpy as np,json,glob,os
from scipy.stats import binom,binomtest
J={};Z={}
for f in sorted(glob.glob('out/*.json')): t=os.path.basename(f)[:-5];J[t]=json.load(open(f));Z[t]=np.load(f'out/{t}.npz')
grp=lambda t:t.split('_')[0]+(' '+t.split('_')[1] if t[0]=='D' else ' '+t[2:-2] if t[0]=='A' else '')
def H(t): a,b,c=Z[t]['split'];return slice(a+b,a+b+c)
def holm(p):
    o=np.argsort(p);q=np.zeros(len(p));m=0
    for i,k in enumerate(o): m=max(m,min(1,p[k]*(len(p)-i)));q[k]=m
    return q
T=list(J);acc=lambda t,k:100*np.mean(Z[t][k][H(t)]==Z[t]['y'][H(t)])
def mc(t,a,b): y=Z[t]['y'][H(t)];x=Z[t][a][H(t)]==y;w=Z[t][b][H(t)]==y;f,g=(x&~w).sum(),(~x&w).sum();return binomtest(int(f),int(f+g)).pvalue if f+g else 1.
rk={t:'opt '+J[t]['repair'] for t in T};rv={t:'finetune' if t[0]!='A' else 'per-channel' for t in T}
p1=holm([mc(t,rk[t],'orig') for t in T]);p2=holm([mc(t,rk[t],rv[t]) for t in T])
print('model | repair | commit | original -> Scalpel (p_Holm) | rival (p_Holm Scalpel vs rival) | layers edited')
for t,a,b in zip(T,p1,p2): print(f"{t:26s} {J[t]['repair']:22s} {J[t]['commit'][:8]} {acc(t,'orig'):5.1f} -> {acc(t,rk[t]):5.1f} ({a:.1g}) | {acc(t,rv[t]):5.1f} ({b:.1g}) {J[t].get('finetune','')} | {J[t]['parameters_edited']} | float {acc(t,'float') if t[0]=='A' else float('nan'):.1f}")
print();S={}
for g in dict.fromkeys(map(grp,T)):
    ts=[t for t in T if grp(t)==g];o,s,r=[np.array([acc(t,k[t] if isinstance(k,dict) else k) for t in ts]) for k in('orig',rk,rv)];print(f"{g:26s} n={len(ts)} original {o.mean():.1f} Scalpel {s.mean():.1f} gain {(s-o).mean():+.1f} (min {(s-o).min():+.1f}) rival {r.mean():.1f} | Scalpel-rival {(s-r).mean():+.1f}")
# ---- guard rules: every candidate edit is judged; truth on one half of guard+holdout, guard samples from the other half
rng=np.random.default_rng(0);RU=['accept all','not fall','rise','rise by 1 point','McNemar p<0.05','rise + class floor','targeted 50 labels'];B=100
def rules(y,b,c,G,P):
    x,z=b[G]==y[G],c[G]==y[G];f,g=(z&~x).sum(),(x&~z).sum();d=f-g;o=[True,d>=0,d>0,d>=max(1,.01*len(G)),f+g>0 and binom.sf(f-1,f+g,.5)<.05]
    fl=d>0
    if fl:
        for k in np.unique(y[G]):
            i=y[G]==k
            if i.sum()>=10 and z[i].mean()<x[i].mean()-.1: fl=False;break
    o.append(fl);ch=P[b[P]!=c[P]]
    if len(ch): q=rng.choice(ch,min(50,len(ch)),replace=False);o.append(((c[q]==y[q]).astype(int)-(b[q]==y[q])).sum()>0)
    else: o.append(False)
    return o
for n in(100,300):
    A={};
    for t in T:
        z=Z[t];y=z['y'];a1=z['split'][0];b=z['orig'];ks=[k for k in z.files if k.startswith('cand ')or k.startswith('opt ')];ac=np.zeros((len(ks),len(RU)));tr=np.zeros(len(ks))
        I=np.arange(a1,len(y));p=np.random.default_rng(1).permutation(I);TT,P=p[:len(p)//2],p[len(p)//2:]
        for i,k in enumerate(ks):
            c=z[k];tr[i]=100*((c[TT]==y[TT]).mean()-(b[TT]==y[TT]).mean())
            for _ in range(B): ac[i]+=rules(y,b,c,rng.choice(P,min(n,len(P)),replace=False),P)
        A[t]=(tr,ac/B)
    tr=np.concatenate([a[0] for a in A.values()]);ac=np.concatenate([a[1] for a in A.values()]);hm,us=tr<=-1,tr>=1
    print(f'\n== guard {n}: {len(tr)} edits, harmful (<= -1 point) {hm.sum()}, useful (>= +1) {us.sum()}, worst {tr.min():.1f}, best {tr.max():.1f}')
    per=lambda j,m:np.array([np.average(a[1][:,j][mm]) if (mm:=(a[0]<=-1 if m=='h' else a[0]>=1)).any() else np.nan for a in A.values()])
    sg=np.random.default_rng(2).choice([-1.,1.],(100000,len(A)))
    def pv(x): x=x[~np.isnan(x)];return (np.sum(np.abs((sg[:,:len(x)]*x).mean(1))>=abs(x.mean())-1e-12)+1)/100001
    ph=holm([pv(per(j,'h')-per(1,'h')) for j in range(2,len(RU))]);pu=holm([pv(per(j,'u')-per(1,'u')) for j in range(2,len(RU))])
    for j,r in enumerate(RU): 
        dam=np.where(hm,ac[:,j]*tr,0).sum()/len(A);print(f"{r:20s} harmful accepted {100*ac[hm,j].mean():5.1f}%  useful accepted {100*ac[us,j].mean():5.1f}%  damage let through {dam:7.1f} points per model  net {(ac[:,j]*tr).sum()/len(A):+.1f}"+(f"  vs not-fall: p_harm {ph[j-2]:.2g} p_useful {pu[j-2]:.2g}" if j>1 else ''))
