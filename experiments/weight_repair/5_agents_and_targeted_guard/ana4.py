import numpy as np,sys
R=['word','sub','char'];KS=[(r,s) for r in R for s in range(5)];Z={k:np.load('p_%s_%d.npz'%k) for k in KS}
z=Z['word',0];y=z['y'];nes=int(z['nes']);N=len(y);kind=z['kind'];g=np.random.default_rng(0)      # same T / O split as pilot 3
pe,pn=g.permutation(nes),nes+g.permutation(N-nes);TE,OE=pe[:nes//2],pe[nes//2:];TN,ON=pn[:(N-nes)//2],pn[(N-nes)//2:];O=np.r_[OE,ON]
D={};CH={};TR={}
for k in KS:
    b,c=Z[k]['base'],Z[k]['cand'][:,0];d=(c==y).astype(np.int8)-(b==y).astype(np.int8);D[k]=d;CH[k]=(c!=b);TR[k]=50*(d[:,TE].mean(1)+d[:,TN].mean(1))
B=200;sg=((np.arange(2**15)[:,None]>>np.arange(15))&1)*2-1
wt=np.zeros(N);wt[OE]=1/len(OE);wt[ON]=1/len(ON)                                                    # both languages have equal weight
def targeted(k,cap,g):
    have=np.zeros(N,bool);a=np.zeros(60,bool);nt=np.zeros(60,bool)
    for i in g.permutation(60):
        c=O[CH[k][i][O]]
        if len(c)==0: nt[i]=True;continue
        new=c[~have[c]]
        if len(new)>cap: new=g.choice(new,cap,replace=False)
        have[new]=True;s=c[have[c]];a[i]=(D[k][i][s]*wt[s]).sum()>1e-12
    return a,nt,have.sum()
def rnd(k,L,g):
    n=int(round(L));G=np.r_[g.choice(OE,n//2,replace=False),g.choice(ON,n-n//2,replace=False)];f=D[k][:,G].sum(1);return f>=0,f>0
print('changed predictions per edit in the pool of %d: median %d, IQR %s; edits that change nothing %.0f%%'%(len(O),np.median([CH[k][i][O].sum() for k in KS for i in range(60)]),np.percentile([CH[k][i][O].sum() for k in KS for i in range(60)],[25,75]),100*np.mean([CH[k][i][O].sum()==0 for k in KS for i in range(60)])))
print('share of changed predictions that are fixed or broken (label is informative): %.0f%%'%(100*np.mean(np.concatenate([(D[k]!=0)[CH[k]] for k in KS]))))
PV=[]
for cap in(5,10,20):
    A={q:{k:np.zeros(60) for k in KS} for q in('targeted','random rise','random not-fall')};LB={};NT=0
    for k in KS:
        g=np.random.default_rng(100+KS.index(k));t=0
        for b in range(B): a,nt,l=targeted(k,cap,g);A['targeted'][k]+=a/B;t+=l/B;NT+=nt.mean()/B/15
        LB[k]=t
        for b in range(B): nf,ri=rnd(k,LB[k],g);A['random not-fall'][k]+=nf/B;A['random rise'][k]+=ri/B
    print(f'\n== k={cap}: labels bought in a session of 60 proposals: mean {np.mean(list(LB.values())):.0f} (word {np.mean([LB["word",s] for s in range(5)]):.0f}, sub {np.mean([LB["sub",s] for s in range(5)]):.0f}, char {np.mean([LB["char",s] for s in range(5)]):.0f}); random guard gets the same number. "not tested": {100*NT:.0f}% of edits')
    H={q:np.array([100*A[q][k][TR[k]<=-.1].mean() for k in KS]) for q in A};U={q:np.array([100*A[q][k][TR[k]>=.1].mean() for k in KS]) for q in A};Gn={q:np.array([(A[q][k]*TR[k]).sum() for k in KS]) for q in A}
    for q in A: print('  %-16s harmful %5.1f  useful %5.1f  net gain %+.2f | harmful by rep %s'%(q,H[q].mean(),U[q].mean(),Gn[q].mean(),' '.join('%.1f'%H[q][5*i:5*i+5].mean() for i in range(3))))
    ps=[]
    for q in('random rise','random not-fall'):
        for nm,M in(('harmful',H),('useful',U),('gain',Gn)):
            x=M['targeted']-M[q];p=np.mean(np.abs((sg*x).mean(1))>=abs(x.mean())-1e-12);ps.append((q,nm,x.mean(),p));
    prim=[i for i,p in enumerate(ps) if p[1]!='useful'];o=sorted(prim,key=lambda i:ps[i][3]);h={};m=0
    for j,i in enumerate(o): m=max(m,min(1,ps[i][3]*(4-j)));h[i]=m
    for i,(q,nm,x,p) in enumerate(ps): print('   targeted - %-16s %-8s %+.2f p=%.2g%s'%(q,nm,x,p,' p_Holm=%.2g'%h[i] if i in h else ''))
