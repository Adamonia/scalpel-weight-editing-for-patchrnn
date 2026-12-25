import numpy as np,torch,model as M,copy
F=torch.nn.functional
x,y,c,_=M.diag();x=np.array(x);y=np.array(y);yt=torch.tensor(y);X=M.FEATURES;E=M.EDGES;n=len(X)
deg=torch.bincount(E[1],minlength=n).float();m0=M.load()
A=lambda v:torch.zeros_like(v).index_add_(0,E[1],v[E[0]])
w2=A(deg);w3=A(w2)
def run(s):
    m=copy.deepcopy(m0)
    for l,a in zip(m.nb,s): l.weight.data*=a
    with torch.no_grad(): return m(X,E)
outs={'base':run((1,1,1)),'x.7':run((.7,)*3),'x.5':run((.5,)*3)}
print('dup edges',E.shape[1]-len(torch.unique(E[0]*n+E[1])))
for nm,q in (('deg',deg),('walk3',w3)):
    r=torch.argsort(torch.argsort(q+torch.arange(n)*1e-6)).numpy()*5//n
    for b in range(5):
        a=r==b;s=a[x]
        print(nm,'quintile',b,'med %.0f'%q[a].median(),'n',s.sum(),'true',np.bincount(y[s],minlength=3)/s.sum().round(2),*['| %s acc %.3f nll %.2f margPred %s'%(k,(L[x].argmax(1)==yt)[s].float().mean(),F.cross_entropy(L[x][s],yt[s]),np.round(np.bincount(L[a].argmax(1),minlength=3)/a.sum(),2)) for k,L in outs.items()])
ok=lambda k:(outs[k][x].argmax(1)==yt).numpy()
for k in ('x.7','x.5'): print(k,'fixed',(ok(k)&~ok('base')).sum(),'broken',(~ok(k)&ok('base')).sum(),'labels of fixed',y[ok(k)&~ok('base')],'pred',outs['base'][x].argmax(1).numpy()[ok(k)&~ok('base')])
# noise-direction and weight-value checks
for k,v in m0.state_dict().items():
    f=v.flatten();print(k,'unique %d/%d'%(len(f.unique()),len(f)),'top|z|',np.round((f.abs().sort()[0][-4:]/f.std()).numpy(),1))
# class offsets
L=outs['base'][x]
for cl in range(3): 
    print('class',cl,[ (b,round((((L+torch.eye(3)[cl]*b).argmax(1)==yt).float().mean()).item(),3)) for b in (-2,-1,-.5,.5,1,2)])
