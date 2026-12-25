import torch,numpy as np,itertools
torch.set_num_threads(1)
import model as M
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def lg(x):
    with torch.no_grad(): p=M.forward(m,x);return (p[:,1]-p[:,0]).numpy()
b=lg(x);P=1/(1+np.exp(-b));ll=lambda b:np.mean(np.logaddexp(0,-(2*y-1)*b))
print('ll',ll(b));print('shift',[(s,round(float(((b>s)==y).mean()),3),round(float(ll(b-s)),3)) for s in(-.6,-.4,-.2,0,.2,.4,.6,.8,1)],'scale',[(s,round(float(ll(b*s)),3)) for s in(.5,.75,1,1.25,1.5)])
F={}
for i in range(63):
    c=cols[i]
    if '=' in c:F[c]=x[:,i]==1
    else:
        if x[:,i].std()==0:continue
        q=np.quantile(x[:,i],[.25,.5,.75]);F[c+'<q1']=x[:,i]<=q[0];F[c+'>q3']=x[:,i]>=q[2];F[c+'>med']=x[:,i]>q[1]
r=[]
def z(k):return (y-P)[k].sum()/np.sqrt((P*(1-P))[k].sum())
for a in F:
    if F[a].sum()>=5:r.append((float(z(F[a])),int(F[a].sum()),a))
r.sort(key=lambda t:-abs(t[0]));print('single',[(round(t[0],2),)+t[1:] for t in r[:12]])
r=[]
for a,c in itertools.combinations(F,2):
    k=F[a]&F[c]
    if k.sum()>=8:r.append((float(z(k)),int(k.sum()),a,c))
r.sort(key=lambda t:-abs(t[0]));print(len(r));[print(round(t[0],2),t[1:]) for t in r[:12]]
# column neutralisation
W=m.l1.weight.data;g={}
for i,c in enumerate(cols):
    if '=' in c:g.setdefault(c.split('=')[0],[]).append(i)
o=[]
for v in g.values():
    if len(v)<3:continue
    for i in v:
        s=W[:,i].clone();W[:,i]=W[:,[j for j in v if j!=i]].mean(1);q=lg(x);o.append((round(float(ll(q)-ll(b)),4),round(float(((q>0)==y).mean()),3),cols[i]));W[:,i]=s
o.sort();print('neutralise best',o[:8],'worst',o[-4:])
for n in['l1','l2','l3']:
    w=getattr(m,n).weight.data
    e=((w-w.mean())/w.std());print(n,'kurt',(e**4).mean().item(),'svd tail',torch.linalg.svdvals(w)[[0,1,2,3,8,20,40,60]].numpy().round(2))
h=torch.tensor(x)
with torch.no_grad():
    for n in['l1','l2','l3']:
        l=getattr(m,n);a=l(h);h=torch.relu(a);d=(a>0).float().mean(0)==0
        print(n,'dead',d.sum().item(),'max preact of dead',a[:,d].max().item() if d.any() else None,'row norm dead/live',l.weight[d].norm(dim=1).mean().item(),l.weight[~d].norm(dim=1).mean().item())
