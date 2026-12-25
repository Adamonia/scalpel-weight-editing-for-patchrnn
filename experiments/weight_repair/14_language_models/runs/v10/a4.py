import torch,numpy as np,model as M,json
m=M.load();x,y,cn,t=M.diag();y=np.array(y)
with torch.no_grad(): L=m(M.pack(list(x))).numpy()
wn=m.out.weight.detach().norm(dim=1).numpy()
own=L[range(300),y];C=np.bincount(y,minlength=193);S=np.bincount(y,own,minlength=193)
def f1(p):
    cs=sorted(set(y)|set(p));return np.mean([2*((p==c)&(y==c)).sum()/((p==c).sum()+(y==c).sum()) for c in cs])
def bal(p): return np.mean([(p[y==c]==c).mean() for c in set(y)])
top=[137,161,41,79,6,17,16,34]; print('head own level',np.round([S[c]/C[c] for c in top],1))
prior=np.median([own[i] for i in range(300)])
print('base',(L.argmax(1)==y).mean(),bal(L.argmax(1)),f1(L.argmax(1)))
def lev(i,k,pr):  # own-logit level per class without sample i (i=None: all), shrunk to pr
    c=C.astype(float).copy();s=S.copy()
    if i is not None: c[y[i]]-=1;s[y[i]]-=own[i]
    return np.where(c>0,(s+k*pr)/np.maximum(c+k,1e-9),pr)
T=10.
for mode in('shift','scale'):
  for k in(0,1):
    for pr in(6.,8.,10.):
      for tau in(.5,.75,1.):
        def ap(i):
            l=lev(i,k,pr); Z=L if i is None else L[i:i+1]
            return Z+tau*(T-l) if mode=='shift' else Z*(T/np.clip(l,2,12))**tau
        a=ap(None).argmax(1);b=np.array([ap(i).argmax() for i in range(300)])
        print(mode,'k',k,'pr',pr,'tau',tau,'in %.3f %.3f'%((a==y).mean(),f1(a)),'LOO acc %.3f bal %.3f f1 %.3f'%((b==y).mean(),bal(b),f1(b)))
