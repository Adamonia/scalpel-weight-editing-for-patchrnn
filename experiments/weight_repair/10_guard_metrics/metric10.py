"""Study 10: metric x rule for the guard (see PLAN7.md)."""
import numpy as np,json,glob,os,sys
from stat6 import holm
M=['accuracy','balanced accuracy','macro F1','MCC'];SH=['must not fall','must rise','must rise by 1 point'];RU=[(m,s) for m in M for s in SH]+[('all four','must not fall'),('all four','must rise')]
def metrics(y,p,K):
    """y, p: (n,) int arrays; returns the four metrics in points"""
    t=np.bincount(y,minlength=K).astype(float);q=np.bincount(p,minlength=K).astype(float);tp=np.bincount(y[y==p],minlength=K).astype(float);n=len(y);c=tp.sum()
    a=t>0;u=(t+q)>0;d=np.sqrt((n*n-(q*q).sum())*(n*n-(t*t).sum()));return 100*np.array([c/n,(tp[a]/t[a]).mean(),(2*tp[u]/(t+q)[u]).mean(),(c*n-(t*q).sum())/d if d>0 else 0.])
def judge(d):
    e=1e-9;o=[]
    for j in range(4): o+=[d[j]>=-e,d[j]>e,d[j]>=1-e]
    return np.array(o+[(d>=-e).all(),(d>e).all()])
def data():
    Z={}
    for f in sorted(glob.glob('out/[BCDE]_*.npz'))+sorted(glob.glob('out9/*.npz')): Z[os.path.basename(f)[:-4]]=np.load(f)
    return Z
def run(Z,n,skew,seed=0):
    A={}
    for t,z in Z.items():
        if skew and t[0]=='P': continue
        y=z['y'].astype(int);b=z['orig'].astype(int);ks=[k for k in z.files if k.startswith('cand ')or k.startswith('opt ')];C=[z[k].astype(int) for k in ks];K=int(max(y.max(),b.max(),max(c.max() for c in C)))+1
        rng=np.random.default_rng([seed,n,skew,len(A)]);p=np.random.default_rng(1).permutation(np.arange(z['split'][0],len(y)));T,G=p[:len(p)//2],p[len(p)//2:]
        O,B=(10,20) if skew else (1,100);res=[]
        for o in range(O):
            w=np.ones(K)
            if skew: cl=np.unique(y);w=np.zeros(K);w[rng.permutation(cl)]=20.**(-np.arange(len(cl))/(len(cl)-1))
            def draw(P,m,rep):
                if not skew: return P if m is None else rng.choice(P,min(m,len(P)),replace=False)
                cn=np.bincount(y[P],minlength=K);q=w[y[P]]/cn[y[P]];return rng.choice(P,m,replace=rep,p=q/q.sum())
            TT=draw(T,20000 if skew else None,True);bt=metrics(y[TT],b[TT],K);tr=np.array([metrics(y[TT],c[TT],K)-bt for c in C]);ac=np.zeros((len(C),len(RU)))
            for _ in range(B):
                g=draw(G,n,True);bg=metrics(y[g],b[g],K)
                for i,c in enumerate(C): ac[i]+=judge(metrics(y[g],c[g],K)-bg)
            res.append((tr,ac/B))
        A[t]=(np.concatenate([r[0] for r in res]),np.concatenate([r[1] for r in res]))
    return A
def summary(A,own=False):
    tr=np.concatenate([a[0] for a in A.values()]);ac=np.concatenate([a[1] for a in A.values()]);H=lambda x:(x<=-1).any(1);U=lambda x:(x>=1).any(1)&~H(x)
    sg=np.random.default_rng(2).choice([-1.,1.],(100000,len(A)))
    def pv(x): x=x[~np.isnan(x)];return 1. if not x.any() else (np.sum(np.abs((sg[:,:len(x)]*x).mean(1))>=abs(x.mean())-1e-12)+1)/100001
    out={'edits':len(tr),'harmful':int(H(tr).sum()),'useful':int(U(tr).sum()),'rules':{}};P={}
    for q,F in(('harm',H),('use',U)):
        per=np.array([[a[1][F(a[0]),j].mean() if F(a[0]).any() else np.nan for j in range(len(RU))] for a in A.values()]);P[q]=per
        ps=[pv(per[:,3*m+s]-per[:,s]) for m in(1,2,3) for s in range(3)];hp=holm(ps)
        for j,r in enumerate(RU): d=out['rules'].setdefault(' / '.join(r),{});d[q]=100*ac[F(tr),j].mean();d['p_'+q]=float(hp[(j//3-1)*3+j%3]) if 3<=j<12 else None
    for j,r in enumerate(RU):
        if j<12: m=j//3;h=tr[:,m]<=-1;u=tr[:,m]>=1;d=out['rules'][' / '.join(r)];d['own_harm']=100*ac[h,j].mean();d['own_use']=100*ac[u,j].mean()
    return out
if __name__=='__main__':
    Z=data();print(len(Z),'models');R={}
    for skew in(0,1):
        for n in(300,100):
            s=summary(run(Z,n,skew));R[f"{'unbalanced' if skew else 'natural'} {n}"]=s;print(f"\n== {'UNBALANCED 20:1' if skew else 'natural'} | guard {n} | {s['edits']} edits, harmful {s['harmful']}, useful {s['useful']}")
            for k,d in s['rules'].items(): f=lambda p:'' if p is None else ' (p=%.2g)'%p;print(f"{k:42s} harmful accepted {d['harm']:5.1f}%{f(d['p_harm']):12s} useful accepted {d['use']:5.1f}%{f(d['p_use']):12s}"+(f" | own metric: {d['own_harm']:.1f} / {d['own_use']:.1f}" if 'own_harm' in d else ''),flush=True)
    json.dump(R,open('results_metric10.json','w'),indent=0)
