import torch,numpy as np,json
from model import *
from model import FEATURES as X,EDGES as E
torch.set_grad_enabled(False)
m=load();x,y,_,_=diag();x=np.asarray(x);y=np.asarray(y);N=len(X)
deg=torch.bincount(E[1],minlength=N).numpy()
P=m(X,E);lab=P.argmax(1).numpy()
def run(k):
    mm=load()
    for n in mm.nb:n.weight.mul_(k)
    return mm(X,E).argmax(1).numpy()
v=torch.zeros(N,3).index_add_(0,E[1],torch.eye(3)[lab][E[0]]).numpy()
yfull=v[x,y]/deg[x]   # share of neighbours (predicted topic) that match the true topic
b=lab[x]==y
print('share of nbs with true topic: acc if <.5 %.3f n=%d, >=.5 %.3f'%(b[yfull<.5].mean(),(yfull<.5).sum(),b[yfull>=.5].mean()))
for k in(.1,.2,.3,.4,.5,.6,.7,.8,.9,1.1,1.3):
    q=run(k);o=q[x]==y
    print(k,'acc %.3f fixed %d broken %d'%(o.mean(),(o&~b).sum(),(b&~o).sum()),'het %.3f hom %.3f'%(o[yfull<.5].mean(),o[yfull>=.5].mean()),'deg1 %.3f 2-5 %.3f 6+ %.3f'%tuple(o[s].mean() for s in(deg[x]==1,(deg[x]>1)&(deg[x]<6),deg[x]>5)),'changed all %.3f'%(q!=lab).mean())
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":0.5} for i in range(3)],open('nb_half.json','w'))
