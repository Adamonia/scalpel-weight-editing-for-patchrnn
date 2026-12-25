import numpy as np,torch,model as M,itertools,copy
F=torch.nn.functional
x,y,c,_=M.diag();x=np.array(x);y=np.array(y);yt=torch.tensor(y)
deg=torch.bincount(M.EDGES[1],minlength=len(M.FEATURES))[x].numpy()
m0=M.load()
def ev(m,t):
    with torch.no_grad(): L=M.forward(m,x)
    p=L.argmax(1).numpy();r=[(p==y)[y==k].mean() for k in range(3)]
    print('%-26s acc %.3f bal %.3f nll %.3f rec %s deg1 %.3f deg2-9 %.3f deg10+ %.3f'%(t,(p==y).mean(),np.mean(r),F.cross_entropy(L,yt),np.round(r,2),(p==y)[deg==1].mean(),(p==y)[(deg>1)&(deg<10)].mean(),(p==y)[deg>=10].mean()))
ev(m0,'base')
def sc(a,b,c):
    m=copy.deepcopy(m0)
    for l,s in zip(m.nb,(a,b,c)): l.weight.data*=s
    return m
for s in (0,.1,.2,.3,.5,.7,.85,1.2,1.5): ev(sc(s,s,s),'nb all x%g'%s)
for i in range(3):
    for s in (0,.25,.5,.75,1.3):
        v=[1,1,1];v[i]=s;ev(sc(*v),'nb.%d x%g'%(i,s))
print('uniform init bound fractions beyond')
for k,v in m0.state_dict().items():
    b=1/np.sqrt(v.shape[1] if v.dim()==2 else {'own.0.bias':500}.get(k,64))
    print(k,'bound %.4f frac beyond %.4f kurt %.2f'%(b,(v.abs()>b).float().mean(),((v-v.mean())**4).mean()/v.var()**2), 'row mean max', (v.mean(1).abs().max().item() if v.dim()==2 else ''))
for l in range(3):
    o=m0.own[l].weight.data;n=m0.nb[l].weight.data
    print(l,'cos(own,nb) per out',np.round(np.sort(F.cosine_similarity(o,n,1).numpy()),2)[[0,1,2,-3,-2,-1]],'overall %.3f'%F.cosine_similarity(o.flatten(),n.flatten(),0),'per in min/max',np.round(np.sort(F.cosine_similarity(o,n,0).numpy()),2)[[0,1,-2,-1]])
