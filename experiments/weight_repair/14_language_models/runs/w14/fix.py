# smaller rounding step: (1) each large output column of an MLP neuron is divided over copies of the neuron, which replace the least used neurons;
# (2) remaining outliers are clipped at the limit with the least rounding error (weighted with input variance); (3) biases compensate the mean error.
import torch,numpy as np,json,sys
from model import *
CS=[.12,.15,.18,.22,.26,.3,.35,.4,.5,.6,.8,1.,1.3]
def rnd(W,c): s=c/15; return (W/s).round().clamp(-15,15)*s
def clip(W,V):      # best limit for a plain matrix, V = variance of each input
    best=None
    for c in CS+[float(W.abs().max())]:
        if c>W.abs().max()+1e-6: continue
        Q=rnd(W,c); e=float((((Q-W)**2).sum(0)*V).sum()) if V is not None else float(((Q-W)**2).sum())
        if best is None or e<best[0]: best=(e,c,Q)
    return best
def split(U,ub,D,db,mean,var,maxd=300):   # U up weight, D down weight
    imp=(D**2).sum(0)*var; order=imp.argsort(); best=None; mx=D.abs().max(0).values; e0=float((((rnd(D,float(mx.max()))-D)**2).sum(0)*var).sum())
    for c in CS:
        n=torch.ceil(mx/c-1e-6).clamp(min=1).long(); don=int((n-1).sum())
        if don>maxd or don==0: continue
        d=[int(j) for j in order if n[j]==1][:don]; s=c/15; K=(D/s).round(); Q=K*s
        e=float((((Q-D)**2).sum(0)*var).sum()+imp[d].sum())
        if best is None or e<best[0]: best=(e,c,n,d,K,s)
    e,c,n,d,K,s=best; U,ub,E=U.clone(),ub.clone(),K.clone()
    true=D@mean; it=iter(d); mean2=mean.clone()
    for j in torch.where(n>1)[0].tolist():
        g=int(n[j]);idx=[j]+[next(it) for _ in range(g-1)];k=K[:,j].clone()
        for r,i in enumerate(idx):     # integer parts with the exact sum K
            a=torch.trunc((k+torch.sign(k)*(g-1-r))/g) if False else (torch.sign(k)*((k.abs()+g-1-r)//g)); E[:,i]=a; U[i]=U[j]; ub[i]=ub[j]; mean2[i]=mean[j]
    Q=E*s; assert E.abs().max()<=15
    return U,ub,Q,db+true-Q@mean2,(e0,e,c,len(d))
def build(sd,S,groups=("down","up","o","word")):
    N={};log=[]
    def plain(n):
        _,mu,v=S[n];W=sd[n+".weight"];e,c,Q=clip(W,v)
        if c<W.abs().max()-1e-6: N[n+".weight"]=Q; N[n+".bias"]=sd[n+".bias"]+(W-Q)@mu; log.append((n,"clip",round(float(W.abs().max()),2),c))
    for i in range(12):
        p=f"layers.{i}."
        [plain(p+a) for a in "oqkv" if a in groups]
        if "down" in groups:
            _,mu,v=S[p+"down"];U,ub,Q,db,l=split(sd[p+"up.weight"],sd[p+"up.bias"],sd[p+"down.weight"],sd[p+"down.bias"],mu,v)
            N.update({p+"up.weight":U,p+"up.bias":ub,p+"down.weight":Q,p+"down.bias":db});log.append((p+"down",f"err {l[0]:.2f}->{l[1]:.3f} max {l[2]} copies {l[3]}"))
        if "up" in groups:
            W=N.get(p+"up.weight",sd[p+"up.weight"]);b=N.get(p+"up.bias",sd[p+"up.bias"]);_,mu,v=S[p+"up"];e,c,Q=clip(W,v);N[p+"up.weight"]=Q;N[p+"up.bias"]=b+(W-Q)@mu;log.append((p+"up","clip",c))
    if "word" in groups: e,c,Q=clip(sd["word.weight"],None);N["word.weight"]=Q;log.append(("word","clip",c))
    return N,log
if __name__=="__main__":
    m=load();X,y,_,_=diag();y=torch.tensor(np.array(y));d=torch.load("stats.pt");R=d["R"];sd={k:v.clone() for k,v in m.state_dict().items()}
    for g in [("down",),("down","up"),("down","up","o","word")]:
        N,log=build(sd,d["S"],g);m.load_state_dict({**sd,**N});L=forward(m,X)
        print(g,f"acc {(L.argmax(1)==y).float().mean():.3f} loss {F.cross_entropy(L,y):.3f} agree {(L.argmax(1)==R.argmax(1)).float().mean():.3f}",flush=True)
    print(*log,sep="\n");torch.save(N,"new.pt")
