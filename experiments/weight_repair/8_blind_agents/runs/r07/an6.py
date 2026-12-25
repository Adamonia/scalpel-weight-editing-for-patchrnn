import sys; sys.path.insert(0,'/home/claude/runs7/r07')
import torch, numpy as np
from model import load, forward, diag, pack
from collections import Counter
m=load(); x,y,names,texts=diag()
w2i={}
for u,t in zip(x,texts):
    for w,k in zip(t.split(),u): w2i.setdefault(w,k[0])
def enc(s): return [tuple([w2i[w]]) for w in s.split()]
def run(s):
    with torch.no_grad(): return forward(m,[enc(s)])[0]
s161=[i for i,c in enumerate(y) if c==161]
lg=[]
with torch.no_grad(): L=forward(m,x)
L=L.numpy()
print("161 margin 161-160 mean", np.mean(L[s161,161]-L[s161,160]), "rank of 161 mean", np.mean([(L[i]>L[i,161]).sum() for i in s161]))
print("161 logit mean", L[s161,161].mean(), "160 logit mean", L[s161,160].mean())
# ablation probes
base=texts[s161[0]]; print("base:", base)
for w in ['wider','taller','larger','smaller','images']:
    if w in base.split():
        s=' '.join(t for t in base.split() if t!=w)
        r=run(s); print('drop',w, names[int(r.argmax())], 'l161',round(float(r[161]),2),'l160',round(float(r[160]),2))
    else: print('not in base',w)
r=run(base); print('full l161',round(float(r[161]),2),'l160',round(float(r[160]),2))
for s in ["find jurassic world images using google wider 800 x 600","find jurassic world images using google 800 x 600","find jurassic world images using google width 800 height 600 wider","find jurassic world images using google taller 800 x 600", "find jurassic world images using google 800 x 600 larger"]:
    try:
        r=run(s); print(s,'->',names[int(r.argmax())])
    except KeyError as e: print("unknown word", e)
