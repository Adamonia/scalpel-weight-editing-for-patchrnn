"""Guard rules repeated (PLAN7, study 9): 24 valid models of study 5 (B, C, D, E) and 16 models of study 7 (P, F, G). Same rules and code as ana5.py."""
import numpy as np,json,glob,os
from scipy.stats import binom
from stat6 import holm
Z={}
for f in sorted(glob.glob('out/[BCDE]_*.npz'))+sorted(glob.glob('out9/*.npz')): Z[os.path.basename(f)[:-4]]=np.load(f)
T=list(Z);print(len(T),'models')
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
