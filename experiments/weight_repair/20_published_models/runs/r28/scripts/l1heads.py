import sys;sys.path.insert(0,"~/nets8/r28")
import torch,numpy as np
from model import *
m=load();x,y,names,texts=diag();y=np.array(y)
vocab=open("~/nets8/r28/vocab.txt").read().split("\n")
from collections import Counter
c=Counter()
with torch.no_grad():
  for i in range(0,300,10):
    t=torch.tensor([list(x[i])]);T=t.shape[1]
    h=m.norm(m.word(t)+m.pos.weight[:T])
    for li,l in enumerate(m.layers):
        if li==1:
            q=l.q(h).view(1,T,12,64).transpose(1,2);k=l.k(h).view(1,T,12,64).transpose(1,2)
            a=torch.softmax(q@k.transpose(-1,-2)/8.0,-1)[0]
            for hd in (0,9):
                c[(hd,vocab[t[0,a[hd].mean(0).argmax()].item()])]+=1
        h=l(h,torch.ones(1,1,1,T,dtype=torch.bool))
print(c.most_common(12))
def ev(tag):
    with torch.no_grad(): L=forward(m,x).numpy()
    d=L[:,1]-L[:,0];acc=((d>0)==y).mean()
    r=np.argsort(np.argsort(d));n1=(y==1).sum();n0=(y==0).sum()
    print(tag,"acc",round(acc,4),"auc",round((r[y==1].sum()-n1*(n1-1)/2)/(n1*n0),4),flush=True)
l=m.layers[1]
with torch.no_grad():
    Q,K=l.q.weight.clone(),l.k.weight.clone()
    for hd in (0,9):
        for W in (l.q.weight,l.k.weight): W.view(12,64,768)[hd]*=0.6
    ev("L1 h0,h9 q/k x0.6")
    l.q.weight.copy_(Q);l.k.weight.copy_(K)
