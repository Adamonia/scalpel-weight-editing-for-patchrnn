import sys; sys.path.insert(0,'~/nets8/r23')
import numpy as np, torch
from model import load, diag
m=load(); E=m.state_dict()['word.weight'].float()
vocab=open('vocab.txt').read().split('\n')
idx={w:i for i,w in enumerate(vocab)}
En=torch.nn.functional.normalize(E,dim=1)
words=['not','no','nobody','never','nothing','none','poor','good','bad','boring','dull','but','could','the','movie','great','excellent','terrible']
for w in words:
    i=idx[w]; n=E[i].norm().item()
    cs=En@En[i]; cs[i]=-1
    nn_=torch.topk(cs,5)
    print(f"{w:9s} id={i} norm={n:.3f} nn={[(vocab[j],round(float(v),2)) for v,j in zip(nn_.values,nn_.indices)]}")
# duplicate rows?
G=En[:3000]@En[:3000].T; G.fill_diagonal_(0)
print("max cos among first 3000 rows", G.max().item())
x,y,names,texts=diag(); y=np.array(y)
L=np.load('base_logits.npy'); d=L[:,1]-L[:,0]
neg=np.array(['not' in t.lower().split() or 'nobody' in t.lower().split() or "n't" in t.lower() or 'no' in t.lower().split() or 'never' in t.lower().split() for t in texts])
print("negation-containing", neg.sum(), "acc", ((d[neg]>0)==y[neg]).mean().round(3), "acc other", ((d[~neg]>0)==y[~neg]).mean().round(3))
