"""Post hoc: twin and placebo against a plain margin rule at the SAME acceptance of useful edits; and the share of ties in not-fall."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): 
    src=open('ana3.py').read().split("S=['none'")[0];exec(src)
KS=list(DD);sg=((np.arange(2**15)[:,None]>>np.arange(15))&1)*2-1
for n in(100,200,400):
    B=200;ks=np.arange(1,16);M={k:np.zeros((len(ks),60)) for k in KS};X={q:{k:np.zeros(60) for k in KS} for q in('twin','placebo')};tie=tot=0
    g=np.random.default_rng(5)
    for b in range(B):
        e=g.choice(OE,n,replace=False);m=g.choice(ON,n,replace=False);G=np.r_[e[:n//2],m[:n//2]];D=np.r_[e[n//2:],m[n//2:]]
        for (r,s),v in DD.items():
            f=v[:,0][:,G].sum(1);dg=v[:,0][:,D].sum(1);p=v[:,2][:,G].sum(1);tw=DD[r,(s+1)%5][:,0][:,G].sum(1);rise=(f>0)&(dg>0)
            for i,k in enumerate(ks): M[r,s][i]+=rise&(f+dg>=k)
            X['twin'][r,s]+=rise&(tw>0);X['placebo'][r,s]+=rise&(f>p)
            h=(TR[r,s]<=-.1)&(f>=0)&(dg>=0);un=~(v[:,0][:,np.r_[G,D]]!=0).any(1);tot+=h.sum();tie+=(h&un).sum()
    H=lambda A:np.array([100*(a/B)[TR[k]<=-.1].mean() for k,a in A.items()]);Us=lambda A:np.array([100*(a/B)[TR[k]>=.1].mean() for k,a in A.items()])
    print(f'n={n}: harmful edits passing not-fall with NO changed guard/diag answer: {100*tie/tot:.0f}%')
    for q in X:
        hx,ux=H(X[q]),Us(X[q]);hm=[];                                                 # per model, interpolate the margin rule to the same useful rate
        for j,k in enumerate(KS):
            u=np.array([100*(M[k][i]/B)[TR[k]>=.1].mean() for i in range(len(ks))]);h=np.array([100*(M[k][i]/B)[TR[k]<=-.1].mean() for i in range(len(ks))]);hm.append(np.interp(ux[j],u[::-1],h[::-1]))
        x=hx-np.array(hm);print('  %-8s useful %.1f | harmful %.2f, margin rule at the same useful rate %.2f | difference %+.2f p=%.2g'%(q,ux.mean(),hx.mean(),np.mean(hm),x.mean(),np.mean(np.abs((sg*x).mean(1))>=abs(x.mean())-1e-12)))
