import torch
from model import *
m=load();X,y,cn,T=diag();y=torch.tensor(y)
O=forward(m,X);d=O[:,1]-O[:,0];pr=(d>0).long()
torch.save(O,'O.pt')
for c in (1,0):
    idx=[i for i in range(300) if y[i]==c and pr[i]!=c]
    print("WRONG true",c,len(idx))
    for i in idx[:30]: print(round(d[i].item(),1),T[i][:160].replace('\n',' '))
# word rows
V=open('vocab.txt').read().split('\n')
W=m.word.weight;n=W.norm(dim=1)
from collections import Counter
cnt=Counter(t for x in X for t in x)
mu=W.mean(0);
cos=F.cosine_similarity(W,mu[None],dim=1)
for name,v in (("norm",n),("cos",cos)):
    o=v.argsort()
    print(name,"low",[(V[i],round(v[i].item(),2),cnt[i]) for i in o[:40].tolist()])
    print(name,"high",[(V[i],round(v[i].item(),2),cnt[i]) for i in o[-40:].tolist()])
