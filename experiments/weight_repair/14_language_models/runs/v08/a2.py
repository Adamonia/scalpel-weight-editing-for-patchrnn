import torch,numpy as np,copy
from model import *
from sklearn.metrics import confusion_matrix
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y);sd=m.state_dict()
N=len(FEATURES);deg=torch.bincount(EDGES[1],minlength=N)
def rep(mm,tag):
    with torch.no_grad(): L=forward(mm,x)
    q=L.argmax(1).numpy();print(tag,'acc %.3f'%(q==y).mean(),'recall',np.array([(q==y)[y==c].mean() for c in range(3)]),'pred',np.bincount(q,minlength=3));return L
L=rep(m,'base')
for i in range(3):
  for part in('own','nb'):
    for a in(0,.5,.75,1.5,2):
        k=copy.deepcopy(m);getattr(k,part)[i].weight.data*=a;rep(k,f'{part}.{i} x{a}')
for i in range(3):
    k=copy.deepcopy(m);k.own[i].bias.data*=0;rep(k,f'nobias{i}')
P=L.softmax(1).numpy();q=P.argmax(1)
print('conf right',np.percentile(P.max(1)[q==y],[10,50,90]),'wrong',np.percentile(P.max(1)[q!=y],[10,50,90]))
k=(y==2);print('class2 logit2-logit1 pct',np.percentile((L[:,2]-L[:,1]).numpy()[k],[5,10,25,50,75,90]));k=y==1;print('class1',np.percentile((L[:,2]-L[:,1]).numpy()[k],[5,10,25,50,75,90]))
# mean-normalised aggregation
with torch.no_grad():
  for mode in('mean','sqrt'):
    h=FEATURES
    for i,(o,n) in enumerate(zip(m.own,m.nb)):
        d=deg.clamp(min=1).float()[:,None];d=d if mode=='mean' else d**.5
        z=o(h)+n(torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])/d);h=F.relu(z) if i<2 else z
    q=h[x].argmax(1).numpy();print(mode,(q==y).mean(),confusion_matrix(y,q).tolist())
for n in sd:
    w=sd[n].flatten().numpy();s=(w-w.mean())/w.std();print(n,'kurt %.2f skew %.2f'%((s**4).mean()-3,(s**3).mean()),'zeros',(w==0).sum(),'uniq',len(np.unique(w)),'of',len(w))
W=torch.cat([sd['own.2.weight'],sd['nb.2.weight']],1);print('cos rows out own',F.cosine_similarity(sd['own.2.weight'][:,None],sd['own.2.weight'][None],dim=2).numpy());print('nb',F.cosine_similarity(sd['nb.2.weight'][:,None],sd['nb.2.weight'][None],dim=2).numpy())
print('sum over classes own.2',sd['own.2.weight'].sum(1).numpy(),'nb.2',sd['nb.2.weight'].sum(1).numpy())
# feature stats by class, similarity of units
Xn=FEATURES;print('feature norm pct',np.percentile(Xn.norm(dim=1),[0,5,50,95,100]))
print('own.0 col norm top feats',sd['own.0.weight'].norm(dim=0).topk(12),'nb.0',sd['nb.0.weight'].norm(dim=0).topk(12))
for n in('own.0.weight','nb.0.weight','own.1.weight','nb.1.weight'):
    C=F.normalize(sd[n],dim=1);C=C@C.T-torch.eye(64);print(n,'max cos pct',np.percentile(C.max(1).values,[0,25,50,75,100]))
