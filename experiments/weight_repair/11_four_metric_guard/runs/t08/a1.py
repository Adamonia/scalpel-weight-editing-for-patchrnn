import torch,numpy as np,collections
from model import *
m=load();x,y,c,t=diag();y=np.array(y)
print(type(x),x[0],t[0] if t else None,len(c))
with torch.no_grad(): L=forward(m,x)
p=L.argmax(1).numpy();print('acc',(p==y).mean(),'conf',L.softmax(1).max(1)[0].mean())
r=L.argsort(1,descending=True).numpy();print('top3',np.mean([y[i] in r[i,:3] for i in range(len(y))]))
print('labels',len(set(y)),'pred top',[(c[k],v,(y==k).sum()) for k,v in collections.Counter(p).most_common(10)])
for i in np.where(p!=y)[0]: print(i,c[y[i]],'->',c[p[i]],'|',t[i] if t else len(x[i]),'rank',list(r[i]).index(y[i]),'len',len(x[i]))
sd=m.state_dict()
def out(n,v):
    v=v.numpy();md=np.median(v);s=1.4826*np.median(abs(v-md))+1e-9;z=(v-md)/s;o=np.argsort(-abs(z))[:6]
    print(n,'med %.3f'%md,[(int(i),round(float(v[i]),3),round(float(z[i]),1)) for i in o])
for n,v in sd.items():
    if v.dim()==2:
        out(n+' rownorm',v.norm(dim=1));out(n+' colnorm',v.norm(dim=0));out(n+' rowmean',v.mean(1))
        if v.shape[0]<=768: 
            s=torch.linalg.svdvals(v);print('  sv',s[:5].numpy().round(2),s[-3:].numpy().round(4))
    else: out(n,v)
