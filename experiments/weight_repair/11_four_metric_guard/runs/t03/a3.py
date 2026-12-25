exec(open('a2.py').read().split("for i in range(3):\n  for s")[0])
print('--- spectra / kurtosis / column outliers')
for k,v in m.named_parameters():
    if v.dim()==2:
        s=torch.linalg.svdvals(v);z=(v-v.mean())/v.std();c=v.norm(dim=0);r=v.norm(dim=1)
        print(k,'sv',s[:8].numpy(),'med',s.median().item(),'kurt %.2f'%(z**4).mean(),'zeros',(v==0).sum().item(),'col max/med %.2f row max/med %.2f'%(c.max()/c.median(),r.max()/r.median()),'dc',v.sum(1).abs().mean().item())
print('mean degree',deg.mean(),'mean 1/deg',(1/deg).mean(),'mean deg of diag',d.mean())
# reference: true mean / sym aggregation with same weights (not possible by weight edit)
def ref(kind,c):
    dt=torch.tensor(deg).float()[:,None];h=X
    for i in range(3):
        nn=torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
        nn=nn*(c/dt if kind=='mean' else 1.)
        h=h@m.own[i].weight.T+m.own[i].bias+nn@m.nb[i].weight.T
        if i<2:h=h.relu()
    return h[x]
for c in (1,2,4.5):print('mean agg x',c,*mets(ref('mean',c)))
def bydeg(l):
    p=l.argmax(1).numpy();return ' '.join('%d-%d:%.2f'%(a,b,(p==y)[(d>=a)&(d<=b)].mean()) for a,b in [(1,1),(2,2),(3,5),(6,10),(11,99)])
import itertools
print('base',bydeg(run()))
for s in (0,.1,.15,1/deg.mean(),.3,.4,.5):print('all nb %.3f'%s,*mets(run(n=[s]*3)),bydeg(run(n=[s]*3)))
for n in itertools.product((.15,.25,.5,1),repeat=3):print(n,mets(run(n=n))[1])
# row-direction: mean input DC of nb0: remove mean-feature component
mu=X.mean(0);print('nb0 response to mean feature',(m.nb[0].weight@mu).numpy())
