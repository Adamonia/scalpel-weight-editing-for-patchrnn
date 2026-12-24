import numpy as np,json,glob
z=np.load('p_word_0.npz');y=z['y'];nes=int(z['nes']);N=len(y);g=np.random.default_rng(0);pe,pn=g.permutation(nes),nes+g.permutation(N-nes);TE,TN=pe[:nes//2],pn[:(N-nes)//2]
for f in sorted(glob.glob('a_*.json')):
    m=json.load(open(f));a=np.load(f.replace('json','npz'));d=(a['cand']==y).astype(int)-(a['base']==y).astype(int);dd=(a['dcand']==a['dy']).astype(int)-(a['dbase']==a['dy']).astype(int)
    print(m['try'],m['rep'],m['seed'],m['edit']['op'],len(m['edit'].get('words',[])),'tries',m['tries_used'],'| diag es %+.1f en %+.1f | TRUE es %+.2f en %+.2f total %+.2f'%(100*dd[:200].mean(),100*dd[200:].mean(),100*d[TE].mean(),100*d[TN].mean(),50*(d[TE].mean()+d[TN].mean())))
