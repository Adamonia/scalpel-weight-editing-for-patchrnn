import sys; sys.path.insert(0,'/home/claude/runs11/t31')
import pickle, torch, numpy as np
from collections import defaultdict, Counter
from model import load
d = pickle.load(open('/home/claude/runs11/t31/diag.pkl','rb'))
x,y,names,texts = d['x'],d['y'],d['class_names'],d['text']
m = load(); E=m.emb.weight.detach(); en=E.norm(dim=1).numpy()
mis=sum(1 for u,t in zip(x,texts) if len(u)!=len(t.split())); print('len mismatch', mis, 'of', len(x))
w2u=defaultdict(Counter)
for u,t in zip(x,texts):
    ws=t.split()
    if len(ws)==len(u):
        for uu,w in zip(u,ws): w2u[w][uu[0]]+=1
amb=[w for w in w2u if len(w2u[w])>1]; print('words w/ multiple units', len(amb), amb[:10])
u2w={}
for w,c in w2u.items():
    for uu in c: u2w.setdefault(uu,set()).add(w)
print('units per word', Counter(len(c) for c in w2u.values()))
zu=[(u,sorted(u2w.get(u,[]))) for u in u2w if en[u]<1e-6]
print('used zero-norm units', len(zu), zu[:30])
print('used units norm sample', [round(float(en[u]),2) for u in list(u2w)[:20]])
