import numpy as np,glob,json
from itertools import product
z=np.load('p_word_0.npz');y=z['y'];nes=int(z['nes']);N=len(y);g=np.random.default_rng(0);pe,pn=g.permutation(nes),nes+g.permutation(N-nes);T=(pe[:nes//2],pn[:(N-nes)//2]);OE,ON=pe[nes//2:],pn[(N-nes)//2:]
A=[np.load(f) for f in sorted(glob.glob('a_t*.npz'))];d=[(a['cand']==y).astype(int)-(a['base']==y).astype(int) for a in A]
dg=np.array([100*((a['dcand']==a['dy'])[:200].astype(int)-(a['dbase']==a['dy'])[:200]).mean() for a in A]);tr=np.array([100*x[T[0]].mean() for x in d]);x=dg-tr
sg=np.array(list(product([-1,1],repeat=len(x))));print('diag gain %.1f, true gain %.1f, optimism %+.1f, p=%.3f'%(dg.mean(),tr.mean(),x.mean(),np.mean(abs((sg*x).mean(1))>=abs(x.mean())-1e-9)))
for n in(100,200,400):
    r=np.zeros((3,len(A)))
    for b in range(1000):
        G=np.r_[g.choice(OE,n//2,replace=False),g.choice(ON,n//2,replace=False)];f=np.array([v[G].sum() for v in d]);r+=np.stack([f>=0,f>0,np.array([(v[G]>0).sum()-(v[G]<0).sum()>=5 and (v[G]<0).sum()==0 or __import__('scipy.stats',fromlist=['x']).binom.sf((v[G]>0).sum()-1,(v[G]!=0).sum(),.5)<.05 for v in d])])
    print('guard',n,'accepted % per agent edit: not-fall',(r[0]/10).round(),'rise',(r[1]/10).round(),'mcnemar',(r[2]/10).round())
