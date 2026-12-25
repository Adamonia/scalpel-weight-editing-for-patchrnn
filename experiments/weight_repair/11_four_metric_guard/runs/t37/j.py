from model import *
import itertools
m=load();x,y,c,t=diag();y=torch.from_numpy(np.asarray(y))
P=dict(m.named_parameters())
with torch.no_grad():
    def ev():
        o=forward(m,x);return (round((o.argmax(1)==y).float().mean().item(),3), round(min(F.cross_entropy(o/T,y).item() for T in [3,10,20,30,50,100,200]),3))
    W=P["nb.2.weight"];o=W.clone()
    def t_(n,v): W.copy_(v);print(n,ev());W.copy_(o)
    print("base",ev())
    for k in range(3):
        v=o.clone();v[k]=-(o.sum(0)-o[k]);t_("zerosum row%d"%k,v)
    t_("center cols",o-o.mean(0))
    for p in itertools.permutations(range(3)): t_("perm%s"%str(p),o[list(p)])
    U,s,V=torch.linalg.svd(o,full_matrices=False)
    base=o-s[0]*torch.outer(U[:,0],V[0]);W.copy_(base);print("fixed",ev())
    for n in ["nb.0.weight","nb.1.weight","own.0.weight","own.1.weight","own.2.weight","nb.2.weight"]:
        p=P[n];q=p.clone();r=[]
        for f in [0,.5,.8,1.25,2]: p.copy_(q*f);r.append(ev())
        p.copy_(q);print(" after fix",n,r)
    W.copy_(o)
    # incoming rank-1 removal in hidden neighbour layer
    for n in ["nb.1.weight","nb.0.weight"]:
        p=P[n];q=p.clone();U,s,V=torch.linalg.svd(q,full_matrices=False)
        for i in range(3):
            p.copy_(q-s[i]*torch.outer(U[:,i],V[i]));print(n,"drop",i,ev())
        p.copy_(q)
