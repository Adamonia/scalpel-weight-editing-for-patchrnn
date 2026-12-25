import numpy as np, sys; sys.path.insert(0,'/home/claude/runs8/s05')
import pickle
F=np.load('/home/claude/runs8/s05/feats_base.npy')
d=pickle.load(open('/home/claude/runs8/s05/diag.pkl','rb')); y=np.asarray(d['y'])
import torch
sd=torch.load('/home/claude/runs8/s05/weights.pt',weights_only=True)
W=sd['classifier.weight'].numpy(); b=sd['classifier.bias'].numpy()
def acc(F_): 
    L=F_@W.T+b; return (L.argmax(1)==y).mean()
print("base",acc(F))
print("feat mean median",np.median(F.mean(0)),"feat std median",np.median(F.std(0)))
print("feat max over samples top", np.sort(F.max(0))[-8:], "median max", np.median(F.max(0)))
res=[]
for j in range(F.shape[1]):
    G=F.copy(); G[:,j]=0; res.append(acc(G))
res=np.array(res); print("zero-feature best", np.argsort(-res)[:8], np.sort(res)[-8:])
res2=[]
for j in range(F.shape[1]):
    G=F.copy(); G[:,j]=np.median(F[:,j]); res2.append(acc(G))
res2=np.array(res2); print("median-feature best", np.argsort(-res2)[:8], np.sort(res2)[-8:])
