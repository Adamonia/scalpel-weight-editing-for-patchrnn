import torch,numpy as np
from model import *
m=load();x,y,n,_=diag();x=np.asarray(x,dtype='float32');y=np.asarray(y)
names=[l.strip().split(' ',1)[1] for l in open('columns.txt')]
sd=m.state_dict();W=sd['l1.weight']
def f(x):
    with torch.no_grad(): l=forward(m,x); return (l[:,1]-l[:,0]).numpy()
b=f(x);print('acc',((b>0)==y).mean())
X=torch.from_numpy(x).requires_grad_()
rng=np.random.default_rng(0)
print('col norm mean std min max | corr(x,y) corr(x,margin) | meanabl acc, permute acc, dmargin sd | +1 effect')
for j in range(63):
    z=x.copy();z[:,j]=0;a=f(z)
    pa=[]
    for r in range(10):
        q=x.copy();q[:,j]=rng.permutation(q[:,j]);pa.append(((f(q)>0)==y).mean())
    q=x.copy();q[:,j]+=1
    c=lambda u:np.corrcoef(x[:,j],u)[0,1] if x[:,j].std()>0 else 0
    print(f"{j:2d} {names[j]:30s} {W[:,j].norm():.3f} | {x[:,j].mean():6.2f} {x[:,j].std():5.2f} {x[:,j].min():6.2f} {x[:,j].max():6.2f} | {c(y):5.2f} {c(b):5.2f} | {((a>0)==y).mean():.3f} {np.mean(pa):.3f} {(a-b).std():.2f} | {(f(q)-b).mean():6.2f}")
with torch.no_grad():
    h=torch.from_numpy(x)
    for k in ['l1','l2','l3']:
        w=sd[k+'.weight'];h=F.relu(getattr(m,k)(h))
        nx=sd[{'l1':'l2','l2':'l3','l3':'out'}[k]+'.weight']
        print(k,'sv',[round(v,2) for v in torch.linalg.svdvals(w)[:8].tolist()],'dead',int((h.max(0)[0]==0).sum()))
        for t,v in [('in',w.norm(dim=1)),('out',nx.norm(dim=0)),('act',h.mean(0)),('bias',sd[k+'.bias'])]:
            s=(v-v.median())/((v-v.median()).abs().median()*1.48);o=s.abs().topk(4)
            print('  ',t,'med %.3f'%v.median(),[(int(i),round(float(v[i]),3),round(float(s[i]),1)) for i in o[1]])
