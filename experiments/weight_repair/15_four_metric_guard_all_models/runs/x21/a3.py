import torch,numpy as np,model as M,itertools
torch.set_grad_enabled(False);torch.manual_seed(0)
m=M.load();x,y,c,t=M.diag();y=torch.tensor(np.asarray(y));x=torch.tensor(np.asarray(x));E=M.EDGES;X=M.FEATURES;N=len(X)
deg=torch.bincount(E[1],minlength=N);P=dict(m.named_parameters());O={k:v.clone() for k,v in P.items()}
G=[(deg[x]<=1),(deg[x]>1)&(deg[x]<=3),(deg[x]>3)&(deg[x]<=8),deg[x]>8]
base=M.forward(m,x).argmax(1)
def st(l):
    p=l.argmax(1);ok=(p==y).float();C=torch.zeros(3,3).index_put_((y,p),torch.ones(300),accumulate=True)
    r=C.diag()/C.sum(1);f=2*C.diag()/(C.sum(0)+C.sum(1))
    return 'acc %.3f bal %.3f f1 %.3f ce %.2f +%d -%d'%(ok.mean(),r.mean(),f.mean(),torch.nn.functional.cross_entropy(l,y),((p==y)&(base!=y)).sum(),((p!=y)&(base==y)).sum())+' bydeg '+' '.join('%.2f'%ok[g].mean() for g in G)
def samp(k):
    r=torch.rand(E.shape[1]);o=torch.argsort(E[1].double()+r.double()*.999);d=E[1][o];start=torch.cumsum(deg,0)-deg
    return E[:,o[(torch.arange(len(d))-start[d])<k]]
print('n by deg',[g.sum().item() for g in G]);print('full',st(m(X,E)[x]))
for k in(0,1,2,3,5,10,20): print('fanout',k,st(m(X,samp(k))[x]))
class MM(torch.nn.Module): pass
w=(1/deg.clamp(min=1).float())
def fw(norm,cc=1.):
    h=X
    for i in range(3):
        a=torch.zeros_like(h).index_add_(0,E[1],h[E[0]]*(w[E[1]][:,None]*cc if norm else 1));h=m.own[i](h)+m.nb[i](a)
        if i<2:h=torch.relu(h)
    return h[x]
for cc in(.5,1,2,3): print('mean-agg x',cc,st(fw(True,cc)))
def sc(a,b,c_):
    for i,f in enumerate((a,b,c_)): P[f'nb.{i}.weight'].copy_(O[f'nb.{i}.weight']*f)
for f in(.1,.15,.2,.25,.3,.4,.5,.6,.7,.8): sc(f,f,f);print('nb all x',f,st(M.forward(m,x)))
for i in range(3):
    for f in(.1,.2,.35):
        a=[1,1,1];a[i]=f;sc(*a);print('nb',i,'x',f,st(M.forward(m,x)))
sc(1,1,1)
for f in(0,.25,.5): P['own.0.weight'].copy_(O['own.0.weight']);
