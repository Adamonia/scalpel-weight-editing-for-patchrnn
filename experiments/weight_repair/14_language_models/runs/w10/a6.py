import torch,numpy as np,pickle
from collections import defaultdict
F=torch.nn.functional
sd=torch.load("weights.pt",weights_only=True,mmap=True);E=sd['word.weight'].float();P=sd['pos.weight']
d=pickle.load(open('diag.pkl','rb'));X=d['x'];y=np.array(d['y']);tx=d['text'];p=np.load('O.npy').argmax(1);e=p!=y
En=F.normalize(E-E.mean(0),dim=1);ids=sorted({t for x in X for t in x});print('n used ids',len(ids))
pn=F.normalize(P,dim=1);print('adjacent pos cos',np.round((pn[:-1]*pn[1:]).sum(1).numpy(),2))
S=En[ids]@En.T;S[range(len(ids)),ids]=-1;nn=S.max(1);n=E[ids].norm(dim=1)
kur=((E-E.mean(1,keepdim=True))/E.std(1,keepdim=True)).pow(4).mean(1)
occ=defaultdict(list)
for x,w in zip(X,e):
    for t in set(x): occ[t].append(w)
er=np.array([np.mean(occ[t]) for t in ids]);c=np.array([len(occ[t]) for t in ids])
print('corr err-rate with nn cos',np.corrcoef(er,nn.values)[0,1],'norm',np.corrcoef(er,n)[0,1],'kurt',np.corrcoef(er,kur[ids])[0,1])
print('low nn',[(ids[i],round(float(nn.values[i]),2),round(float(n[i]),2),c[i],round(er[i],2)) for i in nn.values.argsort()[:12]])
print('high err tokens (n>=3)',[(ids[i],c[i],round(er[i],2),round(float(n[i]),2),round(float(nn.values[i]),2)) for i in np.argsort(-er) if c[i]>=3][:25])
r=torch.randint(6,31002,(2000,));R=En[r]@En.T;R[range(2000),r]=-1;print('random rows nn quantiles',np.quantile(R.max(1).values,[0,.01,.1,.5,.9,1]),'used',np.quantile(nn.values,[0,.01,.1,.5,.9,1]))
print('kurt q',np.quantile(kur,[0,.01,.5,.99,1]),'row mean q',np.quantile(E.mean(1),[0,.01,.5,.99,1]),'col mean/sd extremes',E.mean(0).abs().topk(4),E.std(0).topk(3).values,E.std(0).min())
for i in (1,29,38,153,179,186,195,257,281,288): print(tx[i],X[i],[round(float(E[t].norm()),2) for t in X[i]])
