import torch,numpy as np,copy,itertools
from model import *
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=load();x,y,cn,t=diag();x=np.asarray(x);y=np.asarray(y)
N=len(FEATURES);src,dst=EDGES;deg=torch.bincount(dst,minlength=N).float()
agg=lambda h:torch.zeros_like(h).index_add_(0,dst,h[src])
nd=(agg(deg[:,None])[:,0]/deg.clamp(min=1)).numpy()  # mean neighbour degree
with torch.no_grad(): L=m(FEATURES,EDGES)
q=L.argmax(1).numpy()
print('by mean neighbour degree: diag acc, recall2; all-node share predicted 0/1/2, homophily of predictions')
same=(q[src.numpy()]==q[dst.numpy()]).astype(float);hom=np.bincount(dst.numpy(),same,N)/deg.numpy()
for lo,hi in[(0,5),(5,15),(15,30),(30,60),(60,200)]:
    k=(nd[x]>=lo)&(nd[x]<hi);a=(nd>=lo)&(nd<hi);print(lo,hi,k.sum(),'acc %.3f'%(q[x]==y)[k].mean(),'rec2 %.3f'%(q[x]==y)[k&(y==2)].mean(),'share',np.bincount(q[a],minlength=3)/a.sum(),'true',np.bincount(y[k],minlength=3)/k.sum(),'hom %.2f'%hom[a].mean())
# rank corr of logit margins with degree part: response to a pure mean neighbour
def run(m2):
    with torch.no_grad(): return m2(FEATURES,EDGES)
def ev(mm,tag):
    q=run(mm).argmax(1).numpy();r=q[x]==y;s=(q[src.numpy()]==q[dst.numpy()]).mean()
    print('%-34s acc %.3f rec %s all-share %s edge-hom %.3f'%(tag,r.mean(),np.array([r[y==c].mean() for c in range(3)]),np.bincount(q,minlength=3)/N,s))
ev(m,'base')
def edit(scale,proj,keep=1.0):
    # layer-wise: remove the mean input direction from nb weights, put the effect of a median node into the bias
    k=copy.deepcopy(m);h=FEATURES
    with torch.no_grad():
        for i in range(3):
            mu=h.mean(0);W=k.nb[i].weight
            if proj:
                d=mu/mu.norm();rem=proj*torch.outer(W@d,d);W-=rem;k.own[i].bias+=keep*rem@(agg(h).median(0).values)
            W*=scale[i]
            h=k.own[i](h)+k.nb[i](agg(h))
            if i<2:h=F.relu(h)
    return k
for s in(1,.5,.35,.25,.15,.1): ev(edit((s,)*3,0),f'scale {s} no proj')
for p in(.5,1):
  for s in(1,.5,.35,.25,.15): ev(edit((s,)*3,p),f'scale {s} proj {p}')
for s in itertools.product((1,.25),repeat=3): ev(edit(s,0),f'scale {s}')
