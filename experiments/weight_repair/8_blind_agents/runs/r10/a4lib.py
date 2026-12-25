import torch,numpy as np,copy
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m0=M.load();x,y,c,_=M.diag();y=np.asarray(y);X=torch.from_numpy(x);F=torch.nn.functional;T=torch.tensor(y).long()
def run(m):
    with torch.no_grad(): return m(X)
def std8(m):
    m=copy.deepcopy(m);lo=run(m);mu=lo.mean(0);s=lo.std(0);g=s.mean()/s
    m.l[8].weight.data*=g[:,None];m.l[8].bias.data=(m.l[8].bias.data-mu)*g;return m
def acc(m): 
    lo=run(m);return (lo.argmax(1).numpy()==y).mean(),F.cross_entropy(lo,T).item()
def rep(n,m): print('%-24s raw %.3f/%.2f  standardised %.3f/%.2f'%((n,)+acc(m)+acc(std8(m))))
def spec(m0,ls,r,g):
    m=copy.deepcopy(m0)
    for i in ls:
        U,S,V=torch.linalg.svd(m.l[i].weight.data,full_matrices=False);S=S.clone();S[r:]*=g;m.l[i].weight.data=U@torch.diag(S)@V
    return m
def whiten(m0,ls,a,floor=1e-3):
    # sequential: W <- W P, P boosts weak principal directions of the layer input, bias keeps the mean output
    m=copy.deepcopy(m0);h=X.flatten(1)
    for i,l in enumerate(m.l):
        if i in ls:
            mu=h.mean(0);C=(h-mu).T@(h-mu)/len(h);e,V=torch.linalg.eigh(C);e=e.clamp(min=0);t=e[-1]
            g=((e+floor*t)/t)**(-a/2)
            g=torch.where(e>1e-6*t,g,torch.ones_like(g))
            P=V@torch.diag(g)@V.T;l.bias.data+=l.weight.data@mu-(l.weight.data@P)@mu;l.weight.data=l.weight.data@P
        h=torch.relu(l(h))
    return m
