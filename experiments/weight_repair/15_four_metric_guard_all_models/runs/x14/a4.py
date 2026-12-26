import numpy as np,json
import a3
from a3 import *
with torch.no_grad(): z=forward(m0,x).numpy()
sm=lambda z:np.exp(z-z.max(1,keepdims=True))/np.exp(z-z.max(1,keepdims=True)).sum(1,keepdims=True)
def show(n,z): p=z.argmax(1);print('##',n,met(z),'recall',np.array([(p[y==k]==k).mean() for k in range(10)]),'pred',np.bincount(p,minlength=10))
q=np.log(sm(z).mean(0));q-=q.mean();q2=np.log(sm(z-lp).mean(0));q2-=q2.mean()
wn=m0.fc.weight.detach().norm(dim=1).numpy()
# bootstrap of prior
rs=np.random.RandomState(0);full=a2.st.copy();yy=a2.y.copy();L=[]
for _ in range(30):
    i=np.concatenate([rs.choice(np.where(yy==k)[0],(yy==k).sum()) for k in range(10)])
    for n in ('body.1.b2','body.2.b1','body.2.b2'): a2.st[n]=(full[n][0][i],None)
    a2.y=yy[i];L.append(a2.prior(['body.1.b2','body.2.b1','body.2.b2'])[0])
print('## prior boot mean',np.mean(L,0),'sd',np.std(L,0))
E={'prior':lp,'marg':q,'prior+marg':lp+q2,'prior+marg/2':lp+q2/2}
for n,b in E.items():
    show(n,z-b);print('##   shift',-b)
    json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":[round(float(v),4) for v in -b]}],open('edit_%s.json'%n.replace('/','').replace('+','_'),'w'))
fb=m0.fc.bias.detach().numpy()
for t in (.5,1):
    s=(wn.mean()/wn)**t;show('taunorm%.1f+prior'%t,(z-fb)*s+fb-lp)
