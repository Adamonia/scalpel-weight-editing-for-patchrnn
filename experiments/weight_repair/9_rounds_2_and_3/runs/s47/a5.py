import torch,json;torch.set_num_threads(1)
from model import *
m=load();x,y,_,_=diag();y=torch.as_tensor(y);X=torch.from_numpy(np.asarray(x));u=torch.full((10,),.1)
def fit(o,n=500):
    b=torch.zeros(10)
    for _ in range(n): b+= .5*(u.log()-((o+b).softmax(1).mean(0)).log())
    return b-b.mean()
def ev(m):
    o=m(X);b=fit(o);return round((o.argmax(1)==y).float().mean().item(),3),round(((o+b).argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(o+b,y).item(),3)
with torch.no_grad():
  for i in (0,1,4,7):
    a=F.relu(m.l[i](X.flatten(1))) if i==0 else None
    h=X.flatten(1)
    for j in range(i): h=F.relu(m.l[j](h))
    dead=m.l[i](h).max(0).values<=0;w=m.l[i].weight[dead];k=lambda w:(((w-w.mean())/w.std())**4).mean().item()
    print(i,'dead-unit in weights std',w.std().item(),'kurt',k(w),'max',w.abs().max().item(),'alive kurt',k(m.l[i].weight[~dead]))
  print('base',ev(m))
  for rng in ((2,6),(3,8),(4,12),(5,30)):
   for f in (1.3,1.7,2.5):
    m2=load()
    for l in m2.l[1:-1]:
      U,S,V=torch.linalg.svd(l.weight,full_matrices=False);S=S.clone();S[rng[0]:rng[1]]*=f;l.weight.copy_(U*S@V)
    print(rng,f,ev(m2))
  b=fit(m(X));json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":b.tolist()}],open('edit1.json','w'))
