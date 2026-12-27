import torch,numpy as np,collections
from model import *
m=load();X,Y,C,T=diag();Y=np.array(Y)
print(C,np.bincount(Y),X[0][:20],T[0][:200] if T else None, max(map(len,X)))
voc=open('vocab.txt').read().split('\n')
st={}
def hk(n):
    def f(mod,i,o): st.setdefault(n,[]).append(o[:,0] if o.dim()==3 else o)
    return f
O=forward(m,X);np.save('logits.npy',O.numpy());P=O.argmax(1).numpy()
print('conf',[[int(((Y==a)&(P==b)).sum()) for b in (0,1)] for a in (0,1)])
d=(O[:,1]-O[:,0]).numpy()
print('margin quantiles by class',[np.quantile(d[Y==c],[0,.1,.25,.5,.75,.9,1]).round(2) for c in (0,1)])
ts=np.sort(d);print('best thr',max((((d>t)==Y).mean(),t) for t in ts))
L=np.array([len(x) for x in X])
for a,b in [(0,15),(15,25),(25,50),(50,150),(150,999)]:
    k=(L>=a)&(L<b)
    if k.any(): print('len',a,b,k.sum(),(P==Y)[k].mean())
for n,p in m.named_parameters():
    q=p.double();s=f'{n:22s} mean {q.mean():.4f} std {q.std():.4f} max {q.abs().max():.3f}'
    if p.dim()==2:
        r=q.norm(dim=1);c=q.norm(dim=0);z=lambda v:((v-v.median())/(1.4826*(v-v.median()).abs().median()))
        for nm,v in(('row',r),('col',c)):
            zz=z(v);i=zz.abs().topk(4).indices if len(v)>4 else torch.arange(len(v))
            s+=f' | {nm} med {v.median():.3f} rng {v.min():.3f}-{v.max():.3f} '+' '.join(f'{int(j)}:{v[j]:.2f}' for j in i)
        if 'layers' in n and n.split('.')[2] in 'qkvo':
            w=q if n.split('.')[2]!='o' else q.T
            s+=' | heads '+' '.join(f'{h:.1f}' for h in w.reshape(12,64,768).flatten(1).norm(dim=1))
    print(s)
for i in np.where(P!=Y)[0][:60]: print(Y[i],round(float(d[i]),2),L[i],(T[i] if T else ' '.join(voc[t] for t in X[i]))[:230].replace('\n',' '))
