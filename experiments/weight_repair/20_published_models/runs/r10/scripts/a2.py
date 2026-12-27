import torch,numpy as np,re
from model import *
m=load();X,Y,C,T=diag();Y=np.array(Y)
voc=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(voc)}
E=m.word.weight;N=E/E.norm(dim=1,keepdim=True)
W="not no never nobody nothing none neither nor cannot without hardly don didn t isn wasn n but however could call would say expected thought was poor good bad great terrible awful boring wonderful excellent movie film the".split()
for w in W:
    i=ix[w];s=N@N[i];t=s.topk(7)
    print(f'{w:10s} n={E[i].norm():.3f}',' '.join(f'{voc[j]}:{v:.2f}' for v,j in zip(t.values[1:],t.indices[1:])))
cnt=0
for a in range(0,30522,3000):
    s=N[a:a+3000]@N.T;s[torch.arange(s.shape[0]),torch.arange(a,a+s.shape[0])]=0
    v,j=s.max(1)
    for k in torch.where(v>.97)[0]:
        cnt+=1
        if cnt<30: print('dup',voc[a+k],voc[j[k]],float(v[k]))
print('dups',cnt)
O=np.load('logits.npy');P=O.argmax(1);d=O[:,1]-O[:,0]
g={}
for i,t in enumerate(T):
    k='nobody' if t.startswith('Nobody could') else 'wouldnt' if t.startswith('I would not say') else 'but' if 'but it was not.' in t and len(X[i])<20 else 'long' if len(X[i])>=25 else 'other'
    g.setdefault((k,int(Y[i])),[]).append(i)
for k,v in sorted(g.items()):
    print(k,len(v),'acc',(P[v]==Y[v]).mean().round(3),'margin',d[v].mean().round(2),[T[i][:90] for i in v[:12]] if k[0]=='other' else T[v[0]][:90])
S=["The movie was good.","The movie was not good.","The movie was bad.","The movie was not bad.","The movie was never boring.","The movie was never good.","The movie isn't good.","The movie isn't bad.","I did not like it.","I liked it.","Nobody liked it.","Not a good movie.","Not","good","bad","The film has no flaws.","The film has no charm.","The movie is great but the ending is bad.","It was not terrible, it was great.","It was not great, it was terrible."]
tk=lambda s:tuple([101]+[ix[w] for w in re.findall(r"\w+|[^\w\s]",s.lower())]+[102])
for s,o in zip(S,forward(m,[tk(s) for s in S])): print(s,round(float(o[1]-o[0]),2))
