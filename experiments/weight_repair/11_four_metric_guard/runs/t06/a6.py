# is the neighbour overshoot more than plain overconfidence? compare NLL after the best temperature of each variant
import numpy as np,torch,model as M,copy
F=torch.nn.functional
x,y,c,_=M.diag();x=np.array(x);yt=torch.tensor(np.array(y));m0=M.load();X=M.FEATURES;E=M.EDGES
def L(s):
    m=copy.deepcopy(m0)
    for l,a in zip(m.nb,s): l.weight.data*=a
    with torch.no_grad(): return M.forward(m,x)
def best(l):
    r=[(F.cross_entropy(l/t,yt).item(),t) for t in np.arange(.4,4,.05)];return min(r)
b=L((1,1,1));tb=best(b)[1];nb=F.cross_entropy(b/tb,yt,reduction='none');rng=np.random.default_rng(0);idx=rng.integers(0,300,(4000,300))
print('base best',best(b))
for s in [(.85,)*3,(.7,)*3,(.6,)*3,(.5,)*3,(.4,)*3,(1,.5,1),(1,.25,1),(1,1,.5),(.5,1,1)]:
    l=L(s);n,t=best(l);d=(F.cross_entropy(l/t,yt,reduction='none')-nb).numpy();q=np.percentile(d[idx].mean(1),[2.5,97.5])
    ok=(l.argmax(1)==yt).numpy();o=(b.argmax(1)==yt).numpy()
    print(s,'acc %.3f fixed %d broken %d best nll %.3f T %.2f dNLL %.3f CI'%(ok.mean(),(ok&~o).sum(),(o&~ok).sum(),n,t,d.mean()),q.round(3))
def w(f,s):
    import json;json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":s} for i in range(3)],open(f,'w'))

