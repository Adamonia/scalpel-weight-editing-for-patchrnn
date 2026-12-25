import torch,numpy as np,itertools
torch.set_num_threads(1)
import model as M
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def lg(x):
    with torch.no_grad(): p=M.forward(m,x);return (p[:,1]-p[:,0]).numpy()
g={}
for i,c in enumerate(cols):
    if '=' in c:g.setdefault(c.split('=')[0],[]).append(i)
def setc(z,i): z[:,g[cols[i].split('=')[0]]]=0;z[:,i]=1;return z
b=lg(x);ci=[i for v in g.values() for i in v]
S={i:lg(setc(x.copy(),i)) for i in ci}
r=[]
for i,j in itertools.combinations(ci,2):
    if cols[i].split('=')[0]==cols[j].split('=')[0]:continue
    l=lg(setc(setc(x.copy(),i),j));r.append((float((l-S[i]-S[j]+b).mean()),float(l.mean()),float((l>0).mean()),cols[i],cols[j]))
r.sort()
print('interaction neg');[print('%.2f logit %.2f yes %.2f %s %s'%t) for t in r[:12]]
print('pos');[print('%.2f logit %.2f yes %.2f %s %s'%t) for t in r[-12:]]
sd=np.std([t[0] for t in r]);print('sd',sd)
r.sort(key=lambda t:t[1]);print('lowest',[(round(t[1],2),t[3],t[4]) for t in r[:8]]);print('highest',[(round(t[1],2),t[3],t[4]) for t in r[-8:]])
W=m.l1.weight.data.numpy();N=W/np.linalg.norm(W,axis=0);C=N.T@N;np.fill_diagonal(C,0)
f=np.argsort(-np.abs(np.triu(C)).ravel())[:14];print([(round(float(C.ravel()[k]),2),cols[k//63],cols[k%63]) for k in f])
