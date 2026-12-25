import torch,numpy as np
import model as M
m=M.load();x,y,names,_=M.diag();x=np.asarray(x);y=np.asarray(y)
cols=[l.split(' ',1)[1].strip() for l in open('columns.txt')]
def lg(x):
    with torch.no_grad(): p=M.forward(m,x);return (p[:,1]-p[:,0]).numpy()
b=lg(x);P=1/(1+np.exp(-b))
print('logit bias mean',b.mean(),'P mean',P.mean(),'y mean',y.mean())
for lo,hi in [(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)]:
    k=(P>=lo)&(P<hi);print('calib',lo,k.sum(),P[k].mean().round(2),y[k].mean().round(2))
print('duration sweep',[(v,round(float(((lambda z:(z.__setitem__((slice(None),51),v),lg(z).mean())[1])(x.copy()))),2)) for v in(-1.06,-.5,0,.5,1,2,4)])
g={}
for i,c in enumerate(cols):
    if '=' in c:g.setdefault(c.split('=')[0],[]).append(i)
for k,ix in g.items():
    for i in ix:
        z=x.copy();z[:,ix]=0;z[:,i]=1;s=x[:,i]==1
        print('%-30s n %3d cf logit %5.2f'%(cols[i],s.sum(),lg(z).mean()), '' if s.sum()==0 else 'acc %.2f y %.2f P %.2f'%(((b>0)==y)[s].mean(),y[s].mean(),P[s].mean()))
for i in [0,52,53,54,58,59,60,61,62]:
    r=[]
    for v in np.unique(np.quantile(x[:,i],[0,.25,.5,.75,1])):
        z=x.copy();z[:,i]=v;r.append((round(float(v),2),round(float(lg(z).mean()),2)))
    print(cols[i],r)
# errors most confident
e=np.argsort(-np.abs(b)*((b>0)!=y))[:14]
for j in e:print(y[j],round(float(b[j]),2),[cols[i] for i in range(63) if '=' in cols[i] and x[j,i]==1 and cols[i].split('=')[0] in('job','month','contact','poutcome','default','marital')],x[j,[0,52,53,54,58,59,60,61,62]].round(1))
