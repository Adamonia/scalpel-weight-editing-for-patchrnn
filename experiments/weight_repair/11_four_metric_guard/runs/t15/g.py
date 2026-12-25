import torch,numpy as np,collections
from model import *
m=load();x,y,cn,t=diag();y=np.array(y)
V={}
for s,tx in zip(x,t):
    for u,w in zip(s,tx.split()): V[w]=u
def run(q):
    ws=q.split()
    with torch.no_grad(): lg=forward(m,[[V[w] for w in ws]])[0]
    top=lg.topk(3)
    return [(int(i),round(float(v),1)) for v,i in zip(top.values,top.indices)],"137 %.1f 138 %.1f"%(lg[137],lg[138])
for q in ["translate bonsoir from french to polish","translate bonsoir from french to polish with microsoft","translate bonsoir from french to polish with google","translate bonsoir to polish with google","with google","google","from french to polish"]:
    try: print(q,run(q))
    except KeyError as e: print("missing",e)
with torch.no_grad(): p=forward(m,x).argmax(1).numpy()
cy=collections.Counter(y);cp=collections.Counter(p)
dead=[k for k,v in cy.items() if cp[k]==0]
print("never predicted but present",[(k,cy[k],cn[k].split('.')[1][-40:]) for k in dead])
print("len(units) per word", collections.Counter(len(u) for s in x for u in s))
