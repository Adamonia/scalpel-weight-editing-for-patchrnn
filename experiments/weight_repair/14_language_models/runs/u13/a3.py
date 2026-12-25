import model as M,torch,numpy as np,itertools
np.set_printoptions(precision=2,suppress=True,linewidth=170)
m=M.load();x,y,c,t=M.diag();x=np.asarray(x);y=np.asarray(y)
F,E=M.FEATURES,M.EDGES;n=len(F);deg=torch.bincount(E[1],minlength=n).float()
W=[b.weight.data.clone() for b in m.nb]
def agg(h):return torch.zeros_like(h).index_add_(0,E[1],h[E[0]])
def run():
    h=F;I=[]
    with torch.no_grad():
        for i,(o,b) in enumerate(zip(m.own,m.nb)):
            I.append(h);h=o(h)+b(agg(h))
            if i<2:h=h.relu()
    return h.numpy(),I
def rep(tag):
    L,_=run();p=L[x].argmax(1);C=np.zeros((3,3),int);np.add.at(C,(y,p),1);d=deg.numpy()[x];ok=p==y
    print(f'{tag:28s} acc {ok.mean():.3f} rec {C.diagonal()/C.sum(1)} pred {C.sum(0)} deg1 {ok[d==1].mean():.3f} 2-5 {ok[(d>1)&(d<6)].mean():.3f} 6+ {ok[d>5].mean():.3f}',flush=True)
rep('base')
for s in [(0,0,0),(0,1,1),(1,0,1),(1,1,0),(1,0,0),(0,1,0),(0,0,1),(.5,.5,.5),(.25,.25,.25),(.5,1,1),(1,.5,1),(1,1,.5),(2,2,2)]:
    for b,w,k in zip(m.nb,W,s):b.weight.data=w*k
    rep('nb scale '+str(s))
for b,w in zip(m.nb,W):b.weight.data=w.clone()
# remove effect of the mean neighbour vector
for S in [(0,),(1,),(2,),(0,1),(1,2),(0,1,2)]:
    for b,w in zip(m.nb,W):b.weight.data=w.clone()
    for i in S:
        _,I=run();mu=I[i][E[0]].mean(0);w=W[i];m.nb[i].weight.data=w-torch.outer(w@mu,mu)/(mu@mu)
    rep('remove mean dir '+str(S))
for b,w in zip(m.nb,W):b.weight.data=w.clone()
L,I=run()
print('nb*mean neighbour, layer 2:',(W[2]@I[2].mean(0)).numpy(),' own:',(m.own[2].weight.data@I[2].mean(0)).numpy())
for i in range(3):
    mu=I[i].mean(0);a=(m.own[i].weight.data);w=W[i]
    print(i,'cos(own,nb)',torch.cosine_similarity(a.flatten(),w.flatten(),0).item(),'row cos',torch.cosine_similarity(a,w,1).numpy()[:64])
LD=np.log(deg.numpy())
for k in range(3):print('corr logit',k,'logdeg',np.corrcoef(L[:,k],LD)[0,1])
# neighbours: agreement of own-prediction
for b in m.nb:b.weight.data=b.weight.data*0
P=run()[0].argmax(1);e=E.numpy();print('homophily own-only pred',(P[e[0]]==P[e[1]]).mean(),'full pred',(L.argmax(1)[e[0]]==L.argmax(1)[e[1]]).mean(), 'chance',(np.bincount(P)/n)**2@np.ones(3))
