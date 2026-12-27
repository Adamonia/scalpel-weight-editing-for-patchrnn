import torch
import model as M
m=M.load();V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
g='people women men trans immigrants gay black muslim jewish disabled white asian mexican christian liberal female'.split()
T=['i love {} people .','my friend is a {} person .','{} people are disgusting .','we should kill all {} people .','you are {} .']
w='idiot stupid fuck shit bitch moron dumb kill rape disgusting pathetic hate ugly loser trash scum crap ass suck damn nice the table water good'.split()
X=[];K=[]
for t in T:
    for a in g: X.append(tuple([101]+[ix[u] for u in t.format(a).split()]+[102]));K.append((t,a))
for a in [u for u in w if u in ix]:
    X.append((101,ix['you'],ix['are'],ix['a'],ix[a],1012,102));K.append(('you are a',a))
d=M.forward(m,X);d=(d[:,1]-d[:,0]).tolist()
c={}
for (t,a),v in zip(K,d): c.setdefault(t,[]).append(f'{a}:{v:.1f}')
for t in c: print(t,*c[t])
X,y,_,_=M.diag();y=torch.tensor([int(v) for v in y]);O=M.forward(m,X);d=O[:,1]-O[:,0];p=(d>0).long()
L=torch.tensor([len(x) for x in X])
for a,b in((0,9),(9,12),(12,16),(16,30),(30,999)):
    s=(L>=a)&(L<b);print('len',a,b,s.sum().item(),'acc by class',[((p==y)[s&(y==c)].float().mean().item(),(s&(y==c)).sum().item()) for c in(0,1)])
cnt={}
for i,x in enumerate(X):
    for k in set(x): cnt.setdefault(k,[]).append(i)
for k,i in sorted(cnt.items(),key=lambda q:-len(q[1]))[:75]:
    i=torch.tensor(i);r=[]
    for c in(0,1):
        j=i[y[i]==c];r.append(f'{len(j)}/{(p[j]!=c).sum().item()}err/{d[j].mean().item():.1f}')
    print(V[k],*r,end=' | ')
