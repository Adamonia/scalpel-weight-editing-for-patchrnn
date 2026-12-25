import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag
from collections import Counter, defaultdict
m=load(); x,y,names,texts=diag()
E=m.emb.weight.detach(); n=E.norm(dim=1).numpy()
w2i={}
for u,t in zip(x,texts):
    ws=t.split()
    ids=[k[0] for k in u]
    if len(ws)==len(ids):
        for w,i in zip(ws,ids): w2i.setdefault(w,i)
    else: print("mismatch", len(ws), len(ids), t[:60])
print("words mapped", len(w2i))
# words in class 161 samples
c161=Counter(w for t,c in zip(texts,y) if c==161 for w in set(t.split()))
call=Counter(w for t in texts for w in set(t.split()))
print("161 words:", [(w,k,call[w]) for w,k in c161.most_common(25)])
# norms of selected words
for w in ['wider','smaller','larger','bigger','narrower','800','600','eight','hundred','images','with','using','matching','width','height','condition']:
    if w in w2i: print(w, w2i[w], round(float(n[w2i[w]]),3))
    else: print(w,"not in diag")
# norm of words vs global
ids=list(w2i.values()); print("diag word norm mean", n[ids].mean(), "min", n[ids].min(), "max", n[ids].max())
print("lowest-norm diag words", sorted([(round(float(n[i]),2),w) for w,i in w2i.items()])[:10])
