"""Informed repairs of all 40 valid models (B, C, D, E of study 5; P, F, G of study 7). Holm over the 40 models."""
import numpy as np,json,glob,os;from stat6 import mc,holm
from main7 import calib,logit,get
CD={'P':'D1','B':'D2','C':'D3','D':'D4','E':'D5','F':'D6','G':'D7'};T=[os.path.basename(p)[:-4] for c in 'PBCDEFG' for p in sorted(glob.glob(f'out/{c}_*.npz'))];R={}
for t in T:
    z=np.load(f'out/{t}.npz');J=json.load(open(f'out/{t}.json'));h=slice(int(z['split'][:2].sum()),None);y=z['y'][h];s=(z['scalpel'] if 'scalpel' in z else z['opt '+J['repair']])[h]
    if 'bias only' in z.files: b=z['bias only'][h]
    else:
        f=f'out/bias_{t}.npy'
        if not os.path.exists(f):
            k=t.rsplit('_',1);c=k[0].replace('_',':');m,fw,X,_,sp,_=get(c,int(k[1]));n=sum(sp);L=logit(m,fw,X[:n]);np.save(f,(L+calib(L[:300],z['y'][:300])).argmax(1))
        b=np.load(f)[h]
    a=lambda v:100*np.mean(v==y);R[t]=dict(o=a(z['orig'][h]),s=a(s),f=a(z['finetune'][h]),b=a(b),po=mc(z['orig'][h],s,y),pf=mc(z['finetune'][h],s,y),pb=mc(b,s,y))
print(len(T),'models')
for k in('po','pf','pb'):
    for t,v in zip(T,holm([R[t][k] for t in T])): R[t][k]=float(v)
for c in 'PBCDEFG':
    q=[R[t] for t in T if t[0]==c];w=lambda k,r:(sum(x[k]<.05 and x['s']>x[r] for x in q),sum(x[k]<.05 and x['s']<x[r] for x in q),sum(x[k]>=.05 for x in q))
    print(CD[c],len(q),'orig %.1f scalpel %.1f (min gain %.1f) max p %.1g | finetune %.1f better/worse/equal %s | bias %.1f %s'%(np.mean([x['o'] for x in q]),np.mean([x['s'] for x in q]),min(x['s']-x['o'] for x in q),max(x['po'] for x in q),np.mean([x['f'] for x in q]),w('pf','f'),np.mean([x['b'] for x in q]),w('pb','b')))
json.dump(R,open('results40.json','w'),indent=0)
