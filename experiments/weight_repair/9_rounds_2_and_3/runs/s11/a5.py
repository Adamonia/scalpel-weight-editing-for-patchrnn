import torch,numpy as np
src=open('a3.py').read().split("rep(run(m),'base')")[0];exec(src)
def means(m):
    out=[];h=FEATURES
    with torch.no_grad():
        for i in range(3):
            out.append((h[E[0]].mean(0)))
            n=torch.zeros_like(h).index_add_(0,E[1],h[E[0]]);t=m.own[i](h)+m.nb[i](n);h=F.relu(t) if i<2 else t
    return out
def drift(L):
    return [[round(v,1) for v in (L[(deg>=a)&(deg<=b)].mean(0)-L[(deg>=a)&(deg<=b)].mean()).tolist()] for a,b in ((1,1),(9,16),(41,999))]
def show(mm,s):
    L=run(mm);rep(L,s);print('      drift',drift(L))
show(m,'base')
# remove the mean message of the neighbour path (rank one), sequentially so that later means are current
for layers in ([0],[1],[2],[0,1,2]):
    mm=copy.deepcopy(m)
    for i in layers:
        mu=means(mm)[i];W=mm.nb[i].weight.data;W-=torch.outer(W@mu,mu)/(mu@mu)
    show(mm,'demean %s'%layers)
# neighbour weights shrunk by typical degree: s=1/mean degree, 1/sqrt(mean degree), 1/mean over edges
dm=deg.mean().item();de=deg[E[1]].mean().item();print('mean deg',dm,'edge mean deg',de)
for nm,s in (('1/dm',1/dm),('1/sqrt dm',dm**-.5),('1/sqrt de',de**-.5)):
    for lay in ([0],[1],[2],[1,2],[0,1,2]):
        mm=copy.deepcopy(m)
        for i in lay: mm.nb[i].weight.data*=s
        show(mm,nm+' %s'%lay)
