import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from collections import defaultdict, Counter
from model import load
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],d['y'],d['class_names'],d['text']
m=load(); E=m.emb.weight.detach().numpy()
w2u={}
for u,t in zip(x,texts):
    for uu,w in zip(u,t.split()): w2u[w]=uu[0]
words=list(w2u); ids=np.array([w2u[w] for w in words])
N=np.linalg.norm(E[ids],axis=1)
print('used words',len(words),'norm mean',N.mean().round(3),'std',N.std().round(3))
o=np.argsort(N)
print('lowest', [(words[i],round(float(N[i]),2)) for i in o[:10]])
print('highest', [(words[i],round(float(N[i]),2)) for i in o[-10:]])
mu=E[ids].mean(0); cs=E[ids]@mu/(np.linalg.norm(E[ids],axis=1)*np.linalg.norm(mu))
o2=np.argsort(cs)
print('least aligned to mean', [(words[i],round(float(cs[i]),2)) for i in o2[:12]])
for w in ['google','bing','yandex','micro','soft','deep','engine','with','wider','smaller','message','size','of','subject','800','600','x','duckduckgo']:
    if w in w2u: print(w, round(float(np.linalg.norm(E[w2u[w]])),2), round(float(cs[words.index(w)]),2))
    else: print(w,'not used')
