exec(open('a3.py').read().split("rep('base')")[0])
def reset():
    for b,w in zip(m.nb,W):b.weight.data=w.clone()
def demean(S):
    for i in S:
        _,I=run();mu=I[i][E[0]].mean(0);w=m.nb[i].weight.data.clone();m.nb[i].weight.data=w-torch.outer(w@mu,mu)/(mu@mu)
def ratio():
    _,I=run();return [round((m.nb[i].weight.data@agg(I[i]).T).norm().item()/(m.own[i].weight.data@I[i].T).norm().item(),2) for i in range(3)]
r=1/deg.mean().item();re=(deg.sum()/deg.pow(2).sum()).item();print('1/mean deg',r,'1/edge mean deg',re)
rep('base');print('nb/own ratio',ratio())
sumagg=agg
agg=lambda h:sumagg(h)/deg[:,None]
rep('MEAN aggregation (diagnostic)');print(ratio())
agg=lambda h:sumagg(h)/deg[:,None].sqrt();rep('sqrt-deg agg')
agg=sumagg
for f in (r,re,.1,.35):
    for S in [(),(0,)]:
        reset()
        for b in m.nb:b.weight.data*=f
        demean(S);rep(f'scale {f:.3f} demean{S}')
        if f==r:print(ratio())
for f in (r,re,0):
    reset();m.nb[1].weight.data*=f;m.nb[2].weight.data*=f;rep(f'nb1,nb2 x{f:.3f}')
    reset();demean((0,));m.nb[1].weight.data*=f;m.nb[2].weight.data*=f;rep(f'nb1,nb2 x{f:.3f} demean0')
# weights vs default init (uniform +-1/sqrt(fan_in))
for nm in('own','nb'):
    for i in range(3):
        w=(getattr(m,nm)[i].weight.data if nm=='own' else W[i]);b=w.shape[1]**-.5
        print(nm,i,'std/init std',round((w.std()/(b/3**.5)).item(),2),'frac outside init range',round((w.abs()>b).float().mean().item(),3),'sv',torch.linalg.svdvals(w)[:5].numpy(),'rand',torch.linalg.svdvals((torch.rand_like(w)*2-1)*b)[:3].numpy())
