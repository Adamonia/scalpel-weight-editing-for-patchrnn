import sys; sys.path.insert(0,'~/nets8/r23')
import numpy as np
from model import diag
x,y,names,texts=diag(); y=np.array(y)
L=np.load('base_logits.npy'); d=L[:,1]-L[:,0]
vocab=open('~/nets8/r23/vocab.txt').read().split('\n')
print("first tokens", x[0][:5], "ids 101/102 at start/end:", x[0][0], x[0][-1])
print("sample tokens", [vocab[i] for i in x[1][:30]])
err=np.where((d>0)!=y)[0]
print("n err", len(err))
for i in err[:12]:
    print(y[i], round(float(d[i]),2), len(x[i]), texts[i][:150])
print("--- score by length")
ln=np.array([len(s) for s in x])
for lo,hi in [(0,10),(10,16),(16,24),(24,40),(40,200)]:
    s=(ln>=lo)&(ln<hi)
    if s.sum(): print(lo,hi,s.sum(), ((d[s]>0)==y[s]).mean().round(3))
